"""
main.py — 双目立体匹配主程序 (含激光融合)
==========================================
新增按键:
  L — 切换激光模式 (开/关)
  C — 显示 inpaint 修复后的图像 (调试)
"""
import sys, os, time, cv2, numpy as np
import config
from calibration import StereoCalibration, draw_epipolar_lines
from stereo_match import StereoMatcher
from depth import (disparity_to_depth_formula, disparity_to_depth_Q,
                   colorize_disparity, colorize_depth, save_point_cloud_ply)
from laser_steger import LaserSteger, draw_laser_points


def process_frame(rect_left, rect_right, matcher, calib, laser=None):
    t0 = time.time()
    disp, confidence = matcher.compute(rect_left, rect_right)
    t1 = time.time()

    # 激光融合
    laser_results = None
    clean_image = rect_left  # 默认用原图着色
    if laser is not None:
        laser_results = laser.process(rect_left, rect_right, sgbm_disp=disp)
        if laser_results['fused_disp'] is not None:
            disp = laser_results['fused_disp']
        clean_image = laser_results['clean_image']
    t2 = time.time()

    fx = calib.P1[0, 0]
    bl = calib.baseline_mm
    depth = disparity_to_depth_formula(disp, fx, bl)
    points_3d, depth_q = disparity_to_depth_Q(disp, calib.Q)
    t3 = time.time()

    disp_color = colorize_disparity(disp)
    depth_color = colorize_depth(depth)

    valid_disp = disp[disp > 0]
    valid_depth = depth[depth > 0]

    return {
        'disp': disp, 'disp_color': disp_color,
        'confidence': confidence,
        'depth': depth, 'depth_q': depth_q, 'depth_color': depth_color,
        'points_3d': points_3d,
        'clean_image': clean_image,
        'laser_results': laser_results,
        'time_match': (t1-t0)*1000,
        'time_laser': (t2-t1)*1000,
        'time_depth': (t3-t2)*1000,
        'time_total': (t3-t0)*1000,
        'disp_range': (valid_disp.min(), valid_disp.max()) if len(valid_disp)>0 else (0,0),
        'depth_range_mm': (valid_depth.min(), valid_depth.max()) if len(valid_depth)>0 else (0,0),
    }


def overlay_info(img, results, wls_on=True, laser_on=False):
    lines = [
        f"{'WLS' if wls_on else 'RAW'} {'+ LASER' if laser_on else ''}  "
        f"Match:{results['time_match']:.0f}ms "
        f"{'Laser:'+str(int(results['time_laser']))+'ms ' if laser_on else ''}"
        f"Total:{results['time_total']:.0f}ms",
        f"Disp:[{results['disp_range'][0]:.1f},{results['disp_range'][1]:.1f}]px",
        f"Depth:[{results['depth_range_mm'][0]},{results['depth_range_mm'][1]}]mm",
    ]
    if laser_on and results.get('laser_results'):
        lr = results['laser_results']
        lines.append(f"Laser: {len(lr['disparities'])} pts matched")
    for i, text in enumerate(lines):
        cv2.putText(img, text, (5, 15+i*16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,0), 1)
    return img


def save_results(output_dir, rect_left, rect_right, results, frame_id=0):
    os.makedirs(output_dir, exist_ok=True)
    prefix = f"frame_{frame_id:04d}"
    cv2.imwrite(os.path.join(output_dir, f"{prefix}_rect_left.png"), rect_left)
    cv2.imwrite(os.path.join(output_dir, f"{prefix}_rect_right.png"), rect_right)
    cv2.imwrite(os.path.join(output_dir, f"{prefix}_disparity.png"), results['disp_color'])
    cv2.imwrite(os.path.join(output_dir, f"{prefix}_depth_color.png"), results['depth_color'])
    cv2.imwrite(os.path.join(output_dir, f"{prefix}_depth_16bit.png"), results['depth'])
    if results['confidence'] is not None:
        cv2.imwrite(os.path.join(output_dir, f"{prefix}_confidence.png"),
                    np.clip(results['confidence'], 0, 255).astype(np.uint8))
    epi = draw_epipolar_lines(rect_left, rect_right)
    cv2.imwrite(os.path.join(output_dir, f"{prefix}_epipolar.png"), epi)

    # 保存激光相关
    lr = results.get('laser_results')
    if lr is not None:
        cv2.imwrite(os.path.join(output_dir, f"{prefix}_clean.png"), results['clean_image'])
        cv2.imwrite(os.path.join(output_dir, f"{prefix}_laser_mask.png"), lr['laser_mask'])
        if len(lr['pts_left']) > 0:
            vis = draw_laser_points(rect_left, lr['pts_left'])
            cv2.imwrite(os.path.join(output_dir, f"{prefix}_laser_pts.png"), vis)

    print(f"[保存] {output_dir}/{prefix}_*.png")


def run_realtime(camera_device=None):
    if camera_device is None:
        camera_device = config.CAMERA_DEVICE
    calib = StereoCalibration()
    calib.print_summary()
    matcher = StereoMatcher()
    laser = LaserSteger(Q=calib.Q)

    cap = cv2.VideoCapture(camera_device)
    if not cap.isOpened():
        print(f"[错误] 无法打开摄像头 {camera_device}"); return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.TOTAL_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.TOTAL_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
    print(f"[摄像头] {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

    show_mode, paused, frame_id = 'disparity', False, 0
    laser_on = False
    output_dir, results = "output", None
    print("\n[按键] q-退出 s-保存 e-极线 d-切换 p-点云 w-WLS l-激光 c-修复图 空格-暂停")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret: continue
            rect_left, rect_right = calib.rectify_frame(frame)
            results = process_frame(rect_left, rect_right, matcher, calib,
                                    laser=laser if laser_on else None)
            frame_id += 1
        if results is None: continue

        display = overlay_info(
            (results['disp_color'] if show_mode == 'disparity' else results['depth_color']).copy(),
            results, matcher.use_wls, laser_on)
        left_show = rect_left if len(rect_left.shape)==3 else cv2.cvtColor(rect_left, cv2.COLOR_GRAY2BGR)
        cv2.imshow("Stereo Matching", np.concatenate([left_show, display], axis=1))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27): break
        elif key == ord('s'): save_results(output_dir, rect_left, rect_right, results, frame_id)
        elif key == ord('e'): cv2.imshow("Epipolar", draw_epipolar_lines(rect_left, rect_right))
        elif key == ord('d'): show_mode = 'depth' if show_mode == 'disparity' else 'disparity'
        elif key == ord('p'):
            os.makedirs(output_dir, exist_ok=True)
            # 点云用 clean_image 着色 (无激光绿色)
            color_src = results.get('clean_image', rect_left)
            save_point_cloud_ply(
                os.path.join(output_dir, f"pc_{frame_id:04d}.ply"),
                results['points_3d'], color_src,
                confidence=results['confidence'], confidence_threshold=128)
            # 如果有激光点云, 额外保存
            lr = results.get('laser_results')
            if lr is not None and len(lr['points_3d']) > 0:
                from depth import save_point_cloud_ply as save_ply
                laser_colors = laser.get_laser_colors(results['clean_image'], lr['matched_left'])
                # 手动写一个小 PLY
                pts = lr['points_3d']
                n = len(pts)
                ply_path = os.path.join(output_dir, f"pc_laser_{frame_id:04d}.ply")
                with open(ply_path, 'w') as f:
                    f.write(f"ply\nformat ascii 1.0\nelement vertex {n}\n")
                    f.write("property float x\nproperty float y\nproperty float z\n")
                    f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
                    f.write("end_header\n")
                    for i in range(n):
                        r,g,b = (laser_colors[i]*255).astype(int) if i < len(laser_colors) else (255,255,255)
                        f.write(f"{pts[i,0]:.6f} {pts[i,1]:.6f} {pts[i,2]:.6f} {r} {g} {b}\n")
                print(f"[激光点云] {n} 点 -> {ply_path}")
        elif key == ord('w'):
            matcher.use_wls = not matcher.use_wls
            print(f"[WLS] {'启用' if matcher.use_wls else '禁用'}")
        elif key == ord('l'):
            laser_on = not laser_on
            print(f"[激光] {'启用' if laser_on else '禁用'}")
        elif key == ord('c'):
            if results.get('clean_image') is not None:
                cv2.imshow("Clean Image (inpaint)", results['clean_image'])
        elif key == ord(' '): paused = not paused

    cap.release()
    cv2.destroyAllWindows()


def run_offline(left_path, right_path):
    calib = StereoCalibration()
    calib.print_summary()
    matcher = StereoMatcher()
    laser = LaserSteger(Q=calib.Q)

    img = cv2.imread(left_path)
    if img is None:
        print(f"[错误] 无法读取: {left_path}"); return
    h, w = img.shape[:2]
    if right_path is None and w == config.TOTAL_WIDTH and h == config.TOTAL_HEIGHT:
        rect_left, rect_right = calib.rectify_frame(img)
    else:
        img_right = cv2.imread(right_path)
        if img_right is None:
            print(f"[错误] 无法读取: {right_path}"); return
        rect_left, rect_right = calib.rectify(img, img_right)

    # 检测是否有激光 (自动判断)
    laser_mask = laser._detect_laser_mask(rect_left)
    has_laser = np.sum(laser_mask > 0) > 100  # 超过 100 个激光像素才启用
    print(f"[检测] 激光像素: {np.sum(laser_mask > 0)}, {'启用激光模式' if has_laser else '纯SGBM模式'}")

    results = process_frame(rect_left, rect_right, matcher, calib,
                            laser=laser if has_laser else None)

    print(f"\n耗时: {results['time_total']:.1f}ms")
    print(f"视差: [{results['disp_range'][0]:.1f}, {results['disp_range'][1]:.1f}] px")
    print(f"深度: [{results['depth_range_mm'][0]}, {results['depth_range_mm'][1]}] mm")

    output_dir = "output"
    save_results(output_dir, rect_left, rect_right, results, 0)

    # 全局点云 (用 clean_image 着色)
    color_src = results.get('clean_image', rect_left)
    save_point_cloud_ply(
        os.path.join(output_dir, "pointcloud.ply"),
        results['points_3d'], color_src,
        confidence=results['confidence'], confidence_threshold=128)


def main():
    if len(sys.argv) == 1: run_realtime()
    elif len(sys.argv) == 2:
        arg = sys.argv[1]
        run_realtime(int(arg)) if arg.isdigit() else run_offline(arg, None)
    elif len(sys.argv) == 3: run_offline(sys.argv[1], sys.argv[2])

if __name__ == "__main__":
    main()
