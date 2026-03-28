"""
depth.py — 视差图转深度图 + 点云生成
=====================================
新增: 置信度过滤, 只保留高置信度的点进入点云
"""

import cv2
import numpy as np


def disparity_to_depth_formula(disp, focal_length, baseline_mm):
    depth = np.zeros_like(disp, dtype=np.float32)
    valid = disp > 0
    depth[valid] = (focal_length * baseline_mm) / disp[valid]
    depth = np.clip(depth, 0, 65535).astype(np.uint16)
    return depth


def disparity_to_depth_Q(disp, Q):
    points_3d = cv2.reprojectImageTo3D(disp, Q, handleMissingValues=True)
    z = points_3d[:, :, 2]
    valid = np.isfinite(z) & (z > 0) & (z < 100)
    depth_mm = np.zeros_like(z, dtype=np.float32)
    depth_mm[valid] = z[valid] * 1000.0
    depth = np.clip(depth_mm, 0, 65535).astype(np.uint16)
    return points_3d, depth


def colorize_disparity(disp):
    if disp.max() <= 0:
        return np.zeros((*disp.shape, 3), dtype=np.uint8)
    normalized = (disp / disp.max() * 255).astype(np.uint8)
    return cv2.applyColorMap(normalized, cv2.COLORMAP_JET)


def colorize_depth(depth):
    depth_f = depth.astype(np.float32)
    valid = depth_f > 0
    if not np.any(valid):
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    d_min, d_max = depth_f[valid].min(), depth_f[valid].max()
    normalized = np.zeros_like(depth_f, dtype=np.uint8)
    if d_max > d_min:
        normalized[valid] = ((depth_f[valid] - d_min) / (d_max - d_min) * 255).astype(np.uint8)
    return cv2.applyColorMap(normalized, cv2.COLORMAP_JET)


def save_point_cloud_ply(filename, points_3d, colors=None,
                         confidence=None, confidence_threshold=128,
                         max_depth=10.0):
    """
    保存带颜色的 PLY 点云, 支持置信度过滤。

    参数:
        points_3d:             (H, W, 3) 三维坐标
        colors:                (H, W, 3) BGR 图像
        confidence:            (H, W) 置信度图 (0~255), 来自 WLS
        confidence_threshold:  置信度阈值, 低于此值的点被丢弃
        max_depth:             最大深度 (m), 超过此值的点被丢弃
    """
    pts = points_3d.reshape(-1, 3)

    # 基础有效性过滤: 有限值, Z > 0, Z < max_depth
    mask = (np.isfinite(pts).all(axis=1) &
            (pts[:, 2] > 0) &
            (pts[:, 2] < max_depth))

    # 置信度过滤: 丢弃低置信度的点 (无纹理区域, 遮挡区域)
    if confidence is not None:
        conf_flat = confidence.ravel()
        mask &= (conf_flat >= confidence_threshold)

    pts = pts[mask]

    if colors is not None:
        cols = colors.reshape(-1, 3)[mask][:, ::-1]  # BGR -> RGB
    else:
        cols = None

    n = len(pts)
    if n == 0:
        print(f"[点云] 无有效点 (阈值={confidence_threshold}), 未保存")
        return

    # 统计
    if confidence is not None:
        total_pixels = points_3d.shape[0] * points_3d.shape[1]
        n_basic = np.sum(np.isfinite(points_3d.reshape(-1, 3)).all(axis=1) &
                         (points_3d.reshape(-1, 3)[:, 2] > 0))
        print(f"[点云] 置信度过滤: {n_basic} -> {n} 点 "
              f"(阈值={confidence_threshold}, 保留率 {n/max(n_basic,1)*100:.1f}%)")

    with open(filename, 'w') as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if cols is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i in range(n):
            line = f"{pts[i,0]:.6f} {pts[i,1]:.6f} {pts[i,2]:.6f}"
            if cols is not None:
                line += f" {int(cols[i,0])} {int(cols[i,1])} {int(cols[i,2])}"
            f.write(line + "\n")

    print(f"[点云] {n} 个点 -> {filename}")