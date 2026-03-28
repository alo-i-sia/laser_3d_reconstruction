"""
config.py — 双目相机标定参数配置
==================================
从 stereo_calibration.json 加载原始标定参数 (K, D, R, T)。
R1/R2/P1/P2/Q 由 calibration.py 中的 cv2.stereoRectify 计算,
不再依赖 JSON 中的预计算值。
"""

import json
import os
import numpy as np

# ============================================================
# 标定文件路径
# ============================================================
CALIBRATION_FILE = os.path.join(os.path.dirname(__file__), "stereo_calibration.json")

# ============================================================
# 图像尺寸 (2560x960 拼接, 单目 1280x960)
# ============================================================
TOTAL_WIDTH = 2560
TOTAL_HEIGHT = 960
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 960
IMAGE_SIZE = (IMAGE_WIDTH, IMAGE_HEIGHT)
SPLIT_MODE = 'horizontal'

# ============================================================
# 从 JSON 加载标定参数
# ============================================================
def _load_calibration(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"找不到标定文件: {filepath}\n"
            f"请将 stereo_calibration.json 放在与 config.py 同一目录下"
        )
    with open(filepath, 'r') as f:
        data = json.load(f)

    params = {}
    # 必需参数: 内参、畸变、外参
    params['camera_matrix_left']  = np.array(data['camera_matrix_left'],  dtype=np.float64)
    params['camera_matrix_right'] = np.array(data['camera_matrix_right'], dtype=np.float64)
    params['dist_coeffs_left']    = np.array(data['dist_coeffs_left'],    dtype=np.float64).ravel()
    params['dist_coeffs_right']   = np.array(data['dist_coeffs_right'],   dtype=np.float64).ravel()
    params['R'] = np.array(data['R'], dtype=np.float64)
    params['T'] = np.array(data['T'], dtype=np.float64).ravel()
    params['image_size'] = tuple(data.get('image_size', [IMAGE_HEIGHT, IMAGE_WIDTH]))
    params['mean_reprojection_error'] = data.get('mean_reprojection_error', -1)
    return params

_calib = _load_calibration(CALIBRATION_FILE)

# ============================================================
# 导出参数 (只导出原始标定, 校正参数由 calibration.py 计算)
# ============================================================
CAMERA_MATRIX_LEFT  = _calib['camera_matrix_left']
CAMERA_MATRIX_RIGHT = _calib['camera_matrix_right']
DIST_COEFFS_LEFT    = _calib['dist_coeffs_left']
DIST_COEFFS_RIGHT   = _calib['dist_coeffs_right']
R = _calib['R']
T = _calib['T']

BASELINE_M  = float(np.linalg.norm(T))
BASELINE_MM = BASELINE_M * 1000.0

# ============================================================
# SGBM 参数 (细节保留优先)
# ============================================================
SGBM_PARAMS = {
    'preFilterCap': 63,       # 加大, 保留更多梯度信息
    'SADWindowSize': 5,       # 小窗口, 保留细节
    'minDisparity': 0,
    'uniquenessRatio': 5,     # 降低, 保留更多匹配 (减少空洞)
    'speckleWindowSize': 200,
    'speckleRange': 2,
    'disp12MaxDiff': 1,
    'mode': 'HH',            # 全 8 方向搜索, 精度最高
}

# 空洞填充
HOLE_FILL_MAX_WINDOW = 64

# ============================================================
# USB 摄像头
# ============================================================
CAMERA_DEVICE = 0
CAMERA_FPS = 30

# ============================================================
# 加载验证
# ============================================================
print(f"[config] 标定文件: {os.path.basename(CALIBRATION_FILE)}")
print(f"[config] 图像: {IMAGE_WIDTH}x{IMAGE_HEIGHT} (拼接 {TOTAL_WIDTH}x{TOTAL_HEIGHT})")
print(f"[config] 重投影误差: {_calib['mean_reprojection_error']:.4f} px")
print(f"[config] 基线: {BASELINE_MM:.2f} mm")
print(f"[config] 左焦距: fx={CAMERA_MATRIX_LEFT[0,0]:.2f}")
_nd = ((IMAGE_WIDTH // 8) + 15) & -16
print(f"[config] numDisparities = {_nd}")
print(f"[config] SGBM mode = {SGBM_PARAMS['mode']}")