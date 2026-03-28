"""test_offline.py"""
import os, sys, cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import config
from calibration import StereoCalibration, draw_epipolar_lines
from stereo_match import StereoMatcher
from depth import (disparity_to_depth_formula, disparity_to_depth_Q,
                   colorize_disparity, colorize_depth, save_point_cloud_ply)

def generate_synthetic_stereo_pair():
    h, w = config.IMAGE_HEIGHT, config.IMAGE_WIDTH
    np.random.seed(42)
    left = np.zeros((h, w, 3), dtype=np.uint8)
    right = np.zeros((h, w, 3), dtype=np.uint8)
    bg_disp = 8
    for _ in range(6000):
        x, y = np.random.randint(0, w), np.random.randint(0, h)
        c = tuple(int(v) for v in np.random.randint(40, 180, 3))
        r = np.random.randint(1, 4)
        cv2.circle(left, (x, y), r, c, -1)
        cv2.circle(right, (max(0, x - bg_disp), y), r, c, -1)
    fg_disp = 60
    cv2.rectangle(left, (300, 200), (700, 600), (180, 80, 40), -1)
    cv2.rectangle(right, (300-fg_disp, 200), (700-fg_disp, 600), (180, 80, 40), -1)
    for _ in range(1500):
        x, y = np.random.randint(300, 700), np.random.randint(200, 600)
        c = tuple(int(v) for v in np.random.randint(80, 255, 3))
        cv2.circle(left, (x, y), 2, c, -1)
        cv2.circle(right, (max(0, x-fg_disp), y), 2, c, -1)
    mid_disp = 30
    cv2.circle(left, (950, 650), 120, (50, 50, 180), -1)
    cv2.circle(right, (950-mid_disp, 650), 120, (50, 50, 180), -1)
    for _ in range(800):
        a = np.random.uniform(0, 2*np.pi)
        r = np.random.uniform(0, 110)
        dx, dy = int(r*np.cos(a)), int(r*np.sin(a))
        c = tuple(int(v) for v in np.random.randint(30, 160, 3))
        cv2.circle(left, (950+dx, 650+dy), 1, c, -1)
        cv2.circle(right, (950-mid_disp+dx, 650+dy), 1, c, -1)
    return left, right

def main():
    print("=" * 55)
    print("  双目立体匹配 — 离线测试 (1280x960)")
    print("=" * 55)
    calib = StereoCalibration()
    calib.print_summary()
    matcher = StereoMatcher()
    rect_left, rect_right = generate_synthetic_stereo_pair()

    print("\n[1] SGBM + WLS + Guided...")
    disp_wls, confidence = matcher.compute(rect_left, rect_right)
    valid = disp_wls[disp_wls > 0]
    print(f"  视差: [{valid.min():.1f}, {valid.max():.1f}] px" if len(valid) > 0 else "  无有效视差")
    print(f"  置信度范围: [{confidence.min():.0f}, {confidence.max():.0f}]")

    print("[2] 深度转换...")
    fx, bl = calib.P1[0, 0], calib.baseline_mm
    depth = disparity_to_depth_formula(disp_wls, fx, bl)
    vd = depth[depth > 0]
    if len(vd) > 0: print(f"  深度: [{vd.min()} mm, {vd.max()} mm]")

    print("[3] 点云生成 (带置信度过滤)...")
    points_3d, _ = disparity_to_depth_Q(disp_wls, calib.Q)

    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    save_point_cloud_ply(os.path.join(output_dir, "pointcloud.ply"),
                         points_3d, rect_left,
                         confidence=confidence, confidence_threshold=128)

    cv2.imwrite(os.path.join(output_dir, "test_disp_wls.png"), colorize_disparity(disp_wls))
    cv2.imwrite(os.path.join(output_dir, "test_depth.png"), colorize_depth(depth))
    cv2.imwrite(os.path.join(output_dir, "test_confidence.png"),
                np.clip(confidence, 0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(output_dir, "test_epipolar.png"),
                draw_epipolar_lines(rect_left, rect_right))

    print(f"\n✅ 完成! 输出: {output_dir}/")

if __name__ == "__main__":
    main()