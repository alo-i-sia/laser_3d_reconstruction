"""
stereo_match.py — SGBM + WLS + Guided Filter + 置信度
"""

import cv2
import numpy as np
import config


class StereoMatcher:

    def __init__(self, params=None):
        if params is None:
            params = config.SGBM_PARAMS

        w = config.IMAGE_WIDTH
        self.num_disparities = ((w // 8) + 15) & -16

        win_size = params.get('SADWindowSize', 5)
        if win_size <= 0:
            win_size = 3

        self.left_matcher = cv2.StereoSGBM_create(
            minDisparity=params.get('minDisparity', 0),
            numDisparities=self.num_disparities,
            blockSize=win_size
        )
        self.left_matcher.setPreFilterCap(params.get('preFilterCap', 63))
        self.left_matcher.setBlockSize(win_size)
        cn = 3
        self.left_matcher.setP1(8 * cn * win_size * win_size)
        self.left_matcher.setP2(32 * cn * win_size * win_size)
        self.left_matcher.setMinDisparity(params.get('minDisparity', 0))
        self.left_matcher.setNumDisparities(self.num_disparities)
        self.left_matcher.setUniquenessRatio(params.get('uniquenessRatio', 5))
        self.left_matcher.setSpeckleWindowSize(params.get('speckleWindowSize', 200))
        self.left_matcher.setSpeckleRange(params.get('speckleRange', 2))
        self.left_matcher.setDisp12MaxDiff(params.get('disp12MaxDiff', 1))

        mode_map = {
            'SGBM': cv2.StereoSGBM_MODE_SGBM,
            'HH':   cv2.StereoSGBM_MODE_HH,
            '3WAY': cv2.StereoSGBM_MODE_SGBM_3WAY,
        }
        self.left_matcher.setMode(mode_map.get(params.get('mode', 'HH'), cv2.StereoSGBM_MODE_HH))

        self.right_matcher = cv2.ximgproc.createRightMatcher(self.left_matcher)

        self.wls_filter = cv2.ximgproc.createDisparityWLSFilter(self.left_matcher)
        self.wls_filter.setLambda(8000)
        self.wls_filter.setSigmaColor(1.5)

        self.use_wls = True
        self.use_guided = True

        self.guided_radius = 2
        self.guided_eps = 200

        print(f"[SGBM] numDisparities={self.num_disparities}, "
              f"blockSize={win_size}, mode={params.get('mode', 'HH')}")
        print(f"[WLS]  lambda=8000, sigma=1.5")
        print(f"[Guided] radius={self.guided_radius}, eps={self.guided_eps}")

    def compute(self, rect_left, rect_right):
        """
        完整流程: SGBM → WLS → Guided Filter

        返回:
            disp: 视差图 (float32)
            confidence: 置信度图 (float32, 0~255), 值越高越可靠
        """
        disp_left_raw = self.left_matcher.compute(rect_left, rect_right)

        if self.use_wls:
            disp_right_raw = self.right_matcher.compute(rect_right, rect_left)

            disp_filtered = self.wls_filter.filter(
                disparity_map_left=disp_left_raw,
                left_view=rect_left,
                disparity_map_right=disp_right_raw
            )

            # WLS 置信度图: 左右视差一致性检查的结果
            # 值越高表示左右匹配器在该位置的视差越一致, 越可靠
            confidence = self.wls_filter.getConfidenceMap().astype(np.float32)

            disp = disp_filtered.astype(np.float32) / 16.0
        else:
            disp = disp_left_raw.astype(np.float32) / 16.0
            confidence = np.where(disp > 0, 255.0, 0.0).astype(np.float32)

        disp[disp < 0] = 0

        if self.use_guided and disp.max() > 0:
            guide = cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY).astype(np.float32) \
                    if len(rect_left.shape) == 3 else rect_left.astype(np.float32)
            disp = cv2.ximgproc.guidedFilter(guide, disp, self.guided_radius, self.guided_eps)
            disp[disp < 0] = 0

        return disp, confidence

    def compute_raw(self, rect_left, rect_right):
        disp_raw = self.left_matcher.compute(rect_left, rect_right)
        disp = disp_raw.astype(np.float32) / 16.0
        disp[disp < 0] = 0
        return disp


def hole_filling(disp_map, max_window=None):
    if max_window is None:
        max_window = config.HOLE_FILL_MAX_WINDOW
    filled = disp_map.copy()
    if not np.any(filled == 0):
        return filled
    win = max_window
    while win >= 3:
        valid_mask = (filled > 0).astype(np.float32)
        disp_sum = cv2.boxFilter(filled, -1, (win, win), normalize=False,
                                 borderType=cv2.BORDER_REPLICATE)
        count_sum = cv2.boxFilter(valid_mask, -1, (win, win), normalize=False,
                                  borderType=cv2.BORDER_REPLICATE)
        safe_count = np.where(count_sum > 0, count_sum, 1.0)
        filled[filled == 0] = (disp_sum / safe_count)[filled == 0]
        win //= 2
    return filled
