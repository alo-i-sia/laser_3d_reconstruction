"""
calibration.py — 标定参数加载与立体校正
========================================
核心改动:
  R1, R2, P1, P2, Q 不再从 JSON 读取, 而是在 Python 端
  用 cv2.stereoRectify 从原始参数 (K, D, R, T) 直接计算。
  保证与 cv2.initUndistortRectifyMap 完全一致。
"""

import cv2
import numpy as np
import config


class StereoCalibration:

    def __init__(self):
        self.image_size = config.IMAGE_SIZE  # (w, h)
        self.K_left = config.CAMERA_MATRIX_LEFT
        self.K_right = config.CAMERA_MATRIX_RIGHT
        self.D_left = config.DIST_COEFFS_LEFT
        self.D_right = config.DIST_COEFFS_RIGHT

        # 原始外参 (从 JSON 读取)
        self.R = config.R
        self.T = config.T
        self.baseline_mm = config.BASELINE_MM

        # ============================================================
        # 用 OpenCV 的 stereoRectify 计算校正参数
        # 不再使用 JSON 中的 R1/R2/P1/P2/Q (那些可能来自不兼容的实现)
        # ============================================================
        # T 需要是 (3,1) 的列向量
        T_vec = self.T.reshape(3, 1)

        self.R1, self.R2, self.P1, self.P2, self.Q, self.roi_left, self.roi_right = \
            cv2.stereoRectify(
                cameraMatrix1=self.K_left,
                distCoeffs1=self.D_left,
                cameraMatrix2=self.K_right,
                distCoeffs2=self.D_right,
                imageSize=self.image_size,
                R=self.R,
                T=T_vec,
                alpha=0,     # 0: 裁剪无效区域, 1: 保留所有像素
                newImageSize=self.image_size
            )

        print(f"[标定] cv2.stereoRectify 计算完成")
        print(f"[标定] R1 对角线: [{self.R1[0,0]:.5f}, {self.R1[1,1]:.5f}, {self.R1[2,2]:.5f}]")
        print(f"[标定] Q[3,2] = {self.Q[3,2]:.6f}")

        # 检测 180° 翻转
        self.need_flip = (self.R1[0, 0] < 0 and self.R1[1, 1] < 0)
        if self.need_flip:
            print("[标定] 检测到 R1 包含 180 度旋转, 校正后将自动翻转")

        # 预计算校正映射表
        self.map1_left, self.map2_left = cv2.initUndistortRectifyMap(
            self.K_left, self.D_left, self.R1, self.P1,
            self.image_size, cv2.CV_32FC1
        )
        self.map1_right, self.map2_right = cv2.initUndistortRectifyMap(
            self.K_right, self.D_right, self.R2, self.P2,
            self.image_size, cv2.CV_32FC1
        )

        print(f"[标定] 映射表已计算 ({self.image_size[0]}x{self.image_size[1]})")

    def split_frame(self, frame):
        """将拼接帧分割为左右图像"""
        h, w = frame.shape[:2]
        mid = w // 2
        return frame[:, :mid], frame[:, mid:]

    def rectify(self, img_left, img_right):
        """立体校正 + 180° 翻转修正"""
        rect_left = cv2.remap(img_left, self.map1_left, self.map2_left,
                              cv2.INTER_LINEAR)
        rect_right = cv2.remap(img_right, self.map1_right, self.map2_right,
                               cv2.INTER_LINEAR)
        if self.need_flip:
            rect_left = cv2.flip(rect_left, -1)
            rect_right = cv2.flip(rect_right, -1)
        return rect_left, rect_right

    def rectify_frame(self, frame):
        """一步完成: 分割 -> 校正"""
        img_left, img_right = self.split_frame(frame)
        return self.rectify(img_left, img_right)

    def get_focal_length(self):
        return self.P1[0, 0]

    def print_summary(self):
        print("=" * 55)
        print("  双目标定参数摘要")
        print("=" * 55)
        print(f"  图像尺寸:     {self.image_size[0]} x {self.image_size[1]}")
        print(f"  左内参:       fx={self.K_left[0,0]:.2f}  fy={self.K_left[1,1]:.2f}")
        print(f"  右内参:       fx={self.K_right[0,0]:.2f}  fy={self.K_right[1,1]:.2f}")
        print(f"  校正后焦距:   fx={self.P1[0,0]:.3f}")
        print(f"  基线:         {self.baseline_mm:.2f} mm")
        print(f"  Q[3,2]:       {self.Q[3,2]:.6f}")
        bl_from_q = -1.0 / self.Q[3, 2] * 1000 if self.Q[3, 2] != 0 else float('inf')
        print(f"  Q验证基线:    {bl_from_q:.2f} mm")
        print(f"  180翻转修正:  {'是' if self.need_flip else '否'}")
        print(f"  ROI left:     {self.roi_left}")
        print(f"  ROI right:    {self.roi_right}")
        print("=" * 55)


def draw_epipolar_lines(img_left, img_right, num_lines=20):
    """在校正后的图像上画水平对极线"""
    h, w = img_left.shape[:2]
    canvas = np.concatenate([img_left, img_right], axis=1)
    step = h // (num_lines + 1)
    for i in range(1, num_lines + 1):
        y = i * step
        color = (0, 255, 0) if i % 2 == 0 else (0, 200, 255)
        cv2.line(canvas, (0, y), (w * 2, y), color, 1)
    return canvas