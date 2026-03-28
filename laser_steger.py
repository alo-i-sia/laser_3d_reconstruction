"""
laser_steger.py — Steger 双目激光三维重建 + 深度融合
=====================================================
功能:
  1. Steger 亚像素激光中心线提取 (左右图各提取一次)
  2. 极线约束匹配: 同一行上左右中心点配对 → 亚像素视差
  3. Q 矩阵重投影 → 激光线上的高精度三维坐标
  4. 激光颜色修复: inpaint 去除绿色激光 → 干净的点云着色
  5. 深度融合: SGBM 全局深度 + Steger 局部替换

使用:
  from laser_steger import LaserSteger
  laser = LaserSteger(Q=calib.Q)
  results = laser.process(rect_left, rect_right, sgbm_disp, sgbm_confidence)
"""

import cv2
import numpy as np


class LaserSteger:
    """Steger 双目激光重建器"""

    def __init__(self, Q,
                 sigma=1.5,
                 eigenvalue_threshold=5.0,
                 hsv_lower=(35, 40, 100),
                 hsv_upper=(85, 255, 255),
                 min_brightness=80,
                 inpaint_radius=5):
        """
        参数:
            Q:                    4x4 重投影矩阵 (来自 cv2.stereoRectify)
            sigma:                Steger 高斯平滑 sigma
            eigenvalue_threshold: Hessian 特征值阈值 (越大越严格, 越少误检)
            hsv_lower/upper:      激光绿色的 HSV 范围
            min_brightness:       最低亮度阈值 (过滤暗区噪声)
            inpaint_radius:       cv2.inpaint 的修复半径 (像素)
        """
        self.Q = Q
        self.sigma = sigma
        self.eigenvalue_threshold = eigenvalue_threshold
        self.hsv_lower = np.array(hsv_lower)
        self.hsv_upper = np.array(hsv_upper)
        self.min_brightness = min_brightness
        self.inpaint_radius = inpaint_radius

        print(f"[Steger] sigma={sigma}, threshold={eigenvalue_threshold}, "
              f"inpaint_r={inpaint_radius}")

    # ================================================================
    # Step 1: 激光区域预检测 (HSV + 亮度)
    # ================================================================
    def _detect_laser_mask(self, img):
        """
        用 HSV 颜色空间检测绿色激光区域。

        返回:
            mask: uint8 二值掩码, 255=激光区域, 0=非激光区域
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask_color = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)

        # 亮度过滤: 激光线通常很亮
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask_bright = (gray > self.min_brightness).astype(np.uint8) * 255

        # 两个条件同时满足
        mask = cv2.bitwise_and(mask_color, mask_bright)

        # 形态学操作: 去除小噪点, 连接断裂
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        return mask

    # ================================================================
    # Step 2: Steger 亚像素中心线提取
    # ================================================================
    def _steger_extract(self, img, roi_mask=None):
        """
        Steger 算法提取激光中心线的亚像素坐标。

        原理:
          1. 绿色通道高斯平滑
          2. 计算 Hessian 矩阵 (二阶导数 gxx, gxy, gyy)
          3. 对每个像素求 Hessian 的特征值和特征向量
          4. 如果最大特征值的绝对值 > 阈值, 说明这里有脊线
          5. 沿最大特征值对应的特征向量方向做 Taylor 展开, 求亚像素偏移

        参数:
            img:      BGR 图像
            roi_mask: 可选的感兴趣区域 (只在 mask 内提取, 加速)

        返回:
            points: (N, 2) 亚像素坐标 [(row, col), ...], float64
        """
        # 提取绿色通道 (激光波长 532nm)
        green = img[:, :, 1].astype(np.float64)

        # 高斯平滑
        ksize = int(np.ceil(self.sigma * 3)) * 2 + 1
        smooth = cv2.GaussianBlur(green, (ksize, ksize), self.sigma)

        # Hessian 矩阵: 二阶偏导
        gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
        gxx = cv2.Sobel(gx, cv2.CV_64F, 1, 0, ksize=3)
        gxy = cv2.Sobel(gx, cv2.CV_64F, 0, 1, ksize=3)
        gyy = cv2.Sobel(gy, cv2.CV_64F, 0, 1, ksize=3)

        h, w = green.shape
        points = []

        # 确定搜索范围
        if roi_mask is not None:
            ys, xs = np.where(roi_mask > 0)
            if len(ys) == 0:
                return np.empty((0, 2), dtype=np.float64)
            search_coords = zip(ys, xs)
        else:
            search_coords = ((y, x) for y in range(1, h - 1) for x in range(1, w - 1))

        for y, x in search_coords:
            if y <= 0 or y >= h - 1 or x <= 0 or x >= w - 1:
                continue

            # 2x2 Hessian 矩阵
            H = np.array([[gxx[y, x], gxy[y, x]],
                          [gxy[y, x], gyy[y, x]]])

            # 特征值分解
            eigenvalues, eigenvectors = np.linalg.eigh(H)

            # 选绝对值最大的特征值 (脊线方向垂直于此特征向量)
            idx = np.argmax(np.abs(eigenvalues))
            max_eigenvalue = eigenvalues[idx]

            # 激光线是亮脊线 → 特征值应为负且绝对值大
            if max_eigenvalue > -self.eigenvalue_threshold:
                continue

            # 亚像素偏移: 沿特征向量方向做 Taylor 展开
            # t = -g'(0) / g''(0), 其中 g' 是沿特征向量方向的一阶导, g'' 是特征值
            nx, ny = eigenvectors[:, idx]  # 最大特征值对应的特征向量

            # 一阶导在特征向量方向的分量
            g_prime = gx[y, x] * nx + gy[y, x] * ny

            if abs(max_eigenvalue) < 1e-10:
                continue

            t = -g_prime / max_eigenvalue

            # 亚像素坐标
            sub_x = x + t * nx
            sub_y = y + t * ny

            # 偏移不能太大 (超过 0.5 像素说明不在这个像素内)
            if abs(t * nx) > 0.5 or abs(t * ny) > 0.5:
                continue

            points.append((sub_y, sub_x))

        return np.array(points, dtype=np.float64) if points else np.empty((0, 2), dtype=np.float64)

    # ================================================================
    # Step 3: 左右中心线匹配 (极线约束)
    # ================================================================
    def _match_stereo_points(self, pts_left, pts_right, row_tolerance=1.0):
        """
        利用极线约束匹配左右激光中心点。

        校正后的图像中, 同一个三维点在左右图的 y 坐标相同。
        对于左图每个点, 在右图同一行附近找最近的激光点配对。

        参数:
            pts_left:      (N, 2) 左图中心点 [(row, col), ...]
            pts_right:     (M, 2) 右图中心点 [(row, col), ...]
            row_tolerance: 行匹配容差 (像素)

        返回:
            matched_left:  (K, 2) 匹配成功的左图点
            matched_right: (K, 2) 匹配成功的右图点
            disparities:   (K,)   亚像素视差 = u_left - u_right
        """
        if len(pts_left) == 0 or len(pts_right) == 0:
            return (np.empty((0, 2)), np.empty((0, 2)), np.empty(0))

        matched_left = []
        matched_right = []
        disparities = []

        # 按行分桶加速: 把右图点按整数行分组
        right_by_row = {}
        for i, (ry, rx) in enumerate(pts_right):
            row_key = int(round(ry))
            if row_key not in right_by_row:
                right_by_row[row_key] = []
            right_by_row[row_key].append(i)

        for ly, lx in pts_left:
            row_key = int(round(ly))

            # 在容差范围内的行里搜索
            candidates = []
            for r in range(row_key - int(row_tolerance), row_key + int(row_tolerance) + 1):
                if r in right_by_row:
                    candidates.extend(right_by_row[r])

            if not candidates:
                continue

            # 找 y 坐标最接近的右图点
            best_idx = None
            best_dist = float('inf')
            for idx in candidates:
                ry, rx = pts_right[idx]
                dist = abs(ry - ly)
                # 视差必须 > 0 (左图的 x 应大于右图的 x)
                if dist < best_dist and lx > rx:
                    best_dist = dist
                    best_idx = idx

            if best_idx is not None and best_dist <= row_tolerance:
                ry, rx = pts_right[best_idx]
                disp = lx - rx  # 亚像素视差
                if disp > 0:
                    matched_left.append((ly, lx))
                    matched_right.append((ry, rx))
                    disparities.append(disp)

        return (np.array(matched_left) if matched_left else np.empty((0, 2)),
                np.array(matched_right) if matched_right else np.empty((0, 2)),
                np.array(disparities) if disparities else np.empty(0))

    # ================================================================
    # Step 4: Q 矩阵重投影
    # ================================================================
    def _reproject_points(self, matched_left, disparities):
        """
        用 Q 矩阵将亚像素 (u, v, d) 转换为三维坐标。

        Q * [u, v, d, 1]^T = [X*W, Y*W, Z*W, W]
        (X, Y, Z) = (X*W/W, Y*W/W, Z*W/W)

        参数:
            matched_left: (K, 2) 左图匹配点 [(row, col), ...]
            disparities:  (K,)   亚像素视差

        返回:
            points_3d: (K, 3) 三维坐标 [X, Y, Z] (米)
        """
        if len(matched_left) == 0:
            return np.empty((0, 3))

        points_3d = []
        for (row, col), d in zip(matched_left, disparities):
            # Q * [u, v, d, 1]^T
            vec = np.array([col, row, d, 1.0])
            result = self.Q @ vec
            w = result[3]
            if abs(w) < 1e-10:
                continue
            xyz = result[:3] / w
            if np.isfinite(xyz).all() and xyz[2] > 0:
                points_3d.append(xyz)

        return np.array(points_3d) if points_3d else np.empty((0, 3))

    # ================================================================
    # Step 5: 激光颜色修复 (inpaint)
    # ================================================================
    def inpaint_laser(self, img):
        """
        检测并去除图像中的绿色激光, 用周围颜色填充。

        参数:
            img: BGR 图像

        返回:
            clean_img:  修复后的 BGR 图像 (无激光绿色)
            laser_mask: 激光区域掩码 (uint8)
        """
        laser_mask = self._detect_laser_mask(img)

        # 稍微膨胀 mask, 确保激光边缘也被覆盖
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_dilated = cv2.dilate(laser_mask, kernel, iterations=1)

        # inpaint: TELEA 方法 (基于快速行进的修复)
        clean_img = cv2.inpaint(img, mask_dilated, self.inpaint_radius, cv2.INPAINT_TELEA)

        return clean_img, laser_mask

    # ================================================================
    # Step 6: 深度融合 (SGBM + Steger)
    # ================================================================
    def fuse_depth(self, sgbm_disp, laser_points_left, laser_disparities):
        """
        将 Steger 提取的亚像素视差融合到 SGBM 视差图中。

        策略: 在激光线经过的像素位置, 用 Steger 的亚像素视差替换 SGBM 的值。

        参数:
            sgbm_disp:          SGBM 视差图 (H, W), float32
            laser_points_left:  (K, 2) 激光中心点 [(row, col), ...]
            laser_disparities:  (K,)   亚像素视差

        返回:
            fused_disp: 融合后的视差图
        """
        fused = sgbm_disp.copy()

        if len(laser_points_left) == 0:
            return fused

        h, w = fused.shape
        replaced = 0

        for (row, col), d in zip(laser_points_left, laser_disparities):
            r, c = int(round(row)), int(round(col))
            if 0 <= r < h and 0 <= c < w:
                fused[r, c] = d
                replaced += 1

        print(f"[融合] Steger 替换了 {replaced} 个像素的视差")
        return fused

    # ================================================================
    # 完整流程
    # ================================================================
    def process(self, rect_left, rect_right, sgbm_disp=None, sgbm_confidence=None):
        """
        完整的激光双目处理流程。

        参数:
            rect_left, rect_right: 校正后的 BGR 图像
            sgbm_disp:             SGBM 视差图 (可选, 用于融合)
            sgbm_confidence:       SGBM 置信度图 (可选)

        返回:
            results: dict
                'laser_mask':       激光区域掩码
                'clean_image':      inpaint 修复后的图像
                'pts_left':         左图 Steger 中心点 (N, 2)
                'pts_right':        右图 Steger 中心点 (M, 2)
                'matched_left':     匹配成功的左图点 (K, 2)
                'disparities':      亚像素视差 (K,)
                'points_3d':        三维坐标 (K, 3)
                'fused_disp':       融合后的视差图 (如果提供了 sgbm_disp)
        """
        import time
        t0 = time.time()

        # 1. 激光检测 + 颜色修复
        clean_left, laser_mask_left = self.inpaint_laser(rect_left)
        laser_mask_right = self._detect_laser_mask(rect_right)
        t1 = time.time()

        # 2. Steger 提取 (只在激光区域内搜索, 大幅加速)
        pts_left = self._steger_extract(rect_left, roi_mask=laser_mask_left)
        pts_right = self._steger_extract(rect_right, roi_mask=laser_mask_right)
        t2 = time.time()

        print(f"[Steger] 左图: {len(pts_left)} 点, 右图: {len(pts_right)} 点")

        # 3. 极线匹配
        matched_left, matched_right, disparities = \
            self._match_stereo_points(pts_left, pts_right)
        t3 = time.time()

        print(f"[Steger] 匹配成功: {len(disparities)} 对")
        if len(disparities) > 0:
            print(f"  视差范围: [{disparities.min():.2f}, {disparities.max():.2f}] px (亚像素)")

        # 4. Q 矩阵重投影
        points_3d = self._reproject_points(matched_left, disparities)
        t4 = time.time()

        if len(points_3d) > 0:
            print(f"  Z 范围: [{points_3d[:,2].min():.3f}, {points_3d[:,2].max():.3f}] m")

        # 5. 深度融合
        fused_disp = None
        if sgbm_disp is not None:
            fused_disp = self.fuse_depth(sgbm_disp, matched_left, disparities)

        print(f"[Steger] 耗时: 检测 {(t1-t0)*1000:.0f}ms, "
              f"提取 {(t2-t1)*1000:.0f}ms, "
              f"匹配 {(t3-t2)*1000:.0f}ms, "
              f"重投影 {(t4-t3)*1000:.0f}ms")

        return {
            'laser_mask': laser_mask_left,
            'clean_image': clean_left,
            'pts_left': pts_left,
            'pts_right': pts_right,
            'matched_left': matched_left,
            'disparities': disparities,
            'points_3d': points_3d,
            'fused_disp': fused_disp,
        }

    def get_laser_colors(self, clean_image, matched_left):
        """
        从修复后的图像中取激光点的颜色 (无绿色伪影)。

        参数:
            clean_image:   inpaint 修复后的 BGR 图像
            matched_left:  (K, 2) 匹配点 [(row, col), ...]

        返回:
            colors: (K, 3) RGB 归一化颜色
        """
        if len(matched_left) == 0:
            return np.empty((0, 3))

        h, w = clean_image.shape[:2]
        colors = []
        for row, col in matched_left:
            r, c = int(round(row)), int(round(col))
            r = np.clip(r, 0, h - 1)
            c = np.clip(c, 0, w - 1)
            bgr = clean_image[r, c]
            colors.append([bgr[2], bgr[1], bgr[0]])  # BGR -> RGB

        return np.array(colors, dtype=np.float64) / 255.0


def draw_laser_points(img, pts, color=(0, 0, 255), radius=1):
    """在图像上标注 Steger 提取的激光中心点 (调试用)"""
    vis = img.copy()
    for row, col in pts:
        cv2.circle(vis, (int(round(col)), int(round(row))), radius, color, -1)
    return vis
