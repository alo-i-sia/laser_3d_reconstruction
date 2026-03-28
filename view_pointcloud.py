"""
view_pointcloud.py — 三维点云可视化
=====================================
用法:
  python view_pointcloud.py                          # 默认打开 output/pointcloud.ply
  python view_pointcloud.py output/pointcloud.ply    # 指定文件
  python view_pointcloud.py left.png right.png       # 从左右图直接生成并查看

依赖:
  pip install open3d    (推荐, 交互式3D查看)
  如果没有 open3d, 会 fallback 到 matplotlib 的静态3D散点图

操作 (Open3D 窗口):
  鼠标左键拖拽  — 旋转
  鼠标滚轮      — 缩放
  鼠标右键拖拽  — 平移
  R             — 重置视角
  Q / ESC       — 退出
"""

import sys
import os
import numpy as np
import cv2


def generate_pointcloud_from_images(left_path, right_path=None):
    """
    从图像文件生成点云。

    参数:
        left_path:  左图路径, 或 640x240 / 2560x960 拼接图路径
        right_path: 右图路径 (如果是拼接图则为 None)

    返回:
        points: (N, 3) 坐标
        colors: (N, 3) RGB 归一化颜色
    """
    import config
    from calibration import StereoCalibration
    from stereo_match import StereoMatcher
    from depth import disparity_to_depth_Q

    calib = StereoCalibration()
    matcher = StereoMatcher()

    img = cv2.imread(left_path)
    if img is None:
        raise FileNotFoundError(f"无法读取: {left_path}")

    h, w = img.shape[:2]
    if right_path is None and w == config.TOTAL_WIDTH and h == config.TOTAL_HEIGHT:
        print(f"[输入] 拼接图 {w}x{h}")
        rect_left, rect_right = calib.rectify_frame(img)
    elif right_path is not None:
        img_right = cv2.imread(right_path)
        if img_right is None:
            raise FileNotFoundError(f"无法读取: {right_path}")
        print(f"[输入] 左图 + 右图")
        rect_left, rect_right = calib.rectify(img, img_right)
    else:
        raise ValueError(f"图像尺寸 {w}x{h} 不匹配拼接图尺寸 {config.TOTAL_WIDTH}x{config.TOTAL_HEIGHT}")

    # SGBM + WLS + Guided Filter
    print("[处理] SGBM + WLS + Guided Filter...")
    disp = matcher.compute(rect_left, rect_right)

    # Q 矩阵重投影
    print("[处理] 重投影到三维...")
    points_3d, _ = disparity_to_depth_Q(disp, calib.Q)

    # 展平并过滤无效点
    pts = points_3d.reshape(-1, 3)
    cols_bgr = rect_left.reshape(-1, 3)

    # 有效点: 有限值, Z > 0, Z < 10m (过滤太远的噪声)
    mask = (np.isfinite(pts).all(axis=1) &
            (pts[:, 2] > 0) &
            (pts[:, 2] < 10) &
            (disp.ravel() > 0))

    pts = pts[mask]
    cols_rgb = cols_bgr[mask][:, ::-1]  # BGR -> RGB
    cols_normalized = cols_rgb.astype(np.float64) / 255.0

    print(f"[点云] 有效点数: {len(pts)}")
    if len(pts) > 0:
        print(f"  X: [{pts[:,0].min():.3f}, {pts[:,0].max():.3f}] m")
        print(f"  Y: [{pts[:,1].min():.3f}, {pts[:,1].max():.3f}] m")
        print(f"  Z: [{pts[:,2].min():.3f}, {pts[:,2].max():.3f}] m")

    return pts, cols_normalized


def load_ply(filepath):
    """
    读取 PLY 文件, 返回点坐标和颜色。

    返回:
        points: (N, 3)
        colors: (N, 3) 归一化 RGB, 如果 PLY 没有颜色则为 None
    """
    print(f"[加载] {filepath}")

    # 尝试用 Open3D 读取
    try:
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(filepath)
        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors) if pcd.has_colors() else None
        print(f"  点数: {len(points)}")
        return points, colors
    except ImportError:
        pass

    # 手动解析 ASCII PLY
    with open(filepath, 'r') as f:
        header_lines = []
        while True:
            line = f.readline().strip()
            header_lines.append(line)
            if line == 'end_header':
                break

        # 解析顶点数
        n_vertices = 0
        has_color = False
        for line in header_lines:
            if line.startswith('element vertex'):
                n_vertices = int(line.split()[-1])
            if 'red' in line:
                has_color = True

        # 读取数据
        points = []
        colors = []
        for _ in range(n_vertices):
            parts = f.readline().strip().split()
            points.append([float(parts[0]), float(parts[1]), float(parts[2])])
            if has_color and len(parts) >= 6:
                colors.append([int(parts[3])/255.0, int(parts[4])/255.0, int(parts[5])/255.0])

    points = np.array(points)
    colors = np.array(colors) if colors else None
    print(f"  点数: {len(points)}")
    return points, colors


def view_with_open3d(points, colors=None, window_name="Point Cloud"):
    """用 Open3D 交互式查看点云, 默认视角与相机拍摄视角一致"""
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if colors is not None and len(colors) == len(points):
        pcd.colors = o3d.utility.Vector3dVector(colors)

    # 统计滤波去除离群点
    print("[滤波] 统计离群点移除...")
    pcd_filtered, mask = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    n_removed = len(points) - len(mask)
    print(f"  移除 {n_removed} 个离群点, 剩余 {len(mask)} 个")

    # ============================================================
    # 设置初始视角: 与相机拍摄视角一致
    # 相机坐标系: X右, Y下, Z前 (朝远离相机方向)
    # 要从相机位置(原点)往 +Z 方向看
    # ============================================================
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name, width=1280, height=720)
    vis.add_geometry(pcd_filtered)

    # 获取视角控制器
    view_ctl = vis.get_view_control()

    # 计算点云的中心和范围
    bbox = pcd_filtered.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = bbox.get_max_bound() - bbox.get_min_bound()
    max_extent = max(extent)

    # front: 相机朝向 (从相机看向场景, 即 -Z 方向, 因为 Open3D 的 front 是从场景指向相机)
    # lookat: 看向点云中心
    # up: Y 轴朝下在相机坐标系中, 但 Open3D 的 up 是屏幕向上, 所以用 -Y
    view_ctl.set_front([0, 0, -1])    # 相机在 +Z 方向回看 (即从近端看远端)
    view_ctl.set_lookat(center)        # 看向点云中心
    view_ctl.set_up([0, -1, 0])        # Y 朝下 -> 屏幕向上取反
    view_ctl.set_zoom(0.5)             # 缩放, 越小视野越大

    print("\n[查看] Open3D 窗口已打开 (相机视角)")
    print("  鼠标左键 — 旋转  |  滚轮 — 缩放  |  右键 — 平移")
    print("  R — 重置视角  |  Q/ESC — 退出\n")

    vis.run()
    vis.destroy_window()


def view_with_matplotlib(points, colors=None, max_points=50000):
    """用 matplotlib 查看 (静态, 作为 fallback)"""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    # 如果点太多, 随机采样
    if len(points) > max_points:
        idx = np.random.choice(len(points), max_points, replace=False)
        points = points[idx]
        if colors is not None:
            colors = colors[idx]
        print(f"[采样] 随机采样 {max_points} 个点用于显示")

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(points[:, 0], points[:, 1], points[:, 2],
               c=colors if colors is not None else points[:, 2],
               s=0.5, alpha=0.6,
               cmap='viridis' if colors is None else None)

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f'Point Cloud ({len(points)} points)')

    plt.tight_layout()
    plt.show()


def main():
    # 确定输入
    if len(sys.argv) == 1:
        # 无参数: 默认打开 output/pointcloud.ply
        default_ply = os.path.join("output", "pointcloud.ply")
        if os.path.exists(default_ply):
            filepath = default_ply
        else:
            print("用法:")
            print("  python view_pointcloud.py                          # 打开 output/pointcloud.ply")
            print("  python view_pointcloud.py pointcloud.ply           # 指定 PLY 文件")
            print("  python view_pointcloud.py combined.png             # 从拼接图生成")
            print("  python view_pointcloud.py left.png right.png       # 从左右图生成")
            return

    elif len(sys.argv) == 2:
        filepath = sys.argv[1]
    elif len(sys.argv) == 3:
        # 两个图像文件: 从图像生成点云
        pts, cols = generate_pointcloud_from_images(sys.argv[1], sys.argv[2])
        if len(pts) == 0:
            print("[错误] 没有有效的三维点")
            return

        # 选择查看器
        try:
            import open3d
            view_with_open3d(pts, cols)
        except ImportError:
            print("[提示] 未安装 open3d, 使用 matplotlib")
            view_with_matplotlib(pts, cols)
        return
    else:
        print("参数错误")
        return

    # 从文件加载
    if filepath.endswith('.ply'):
        points, colors = load_ply(filepath)
    elif filepath.endswith(('.png', '.jpg', '.bmp')):
        points, colors = generate_pointcloud_from_images(filepath)
    else:
        print(f"[错误] 不支持的文件格式: {filepath}")
        return

    if len(points) == 0:
        print("[错误] 没有有效的三维点")
        return

    # 选择查看器
    try:
        import open3d
        view_with_open3d(points, colors)
    except ImportError:
        print("[提示] 未安装 open3d, 使用 matplotlib (pip install open3d)")
        view_with_matplotlib(points, colors)


if __name__ == "__main__":
    main()