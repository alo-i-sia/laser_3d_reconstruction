"""
从视频中逐帧提取图像，并将 2560x960 的帧左右切割为两张 1280x960 的图像，
分别保存到 left/ 和 right/ 文件夹。

用法: python split_stereo_frames.py <视频文件路径> [输出目录]
"""

import cv2
import os
import sys
import argparse


def split_stereo_video(video_path: str, output_dir: str = "output"):
    # 创建输出文件夹
    left_dir = os.path.join(output_dir, "left")
    right_dir = os.path.join(output_dir, "right")
    os.makedirs(left_dir, exist_ok=True)
    os.makedirs(right_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[错误] 无法打开视频文件: {video_path}")
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"视频信息: {width}x{height}, {fps:.1f} FPS, 共 {total_frames} 帧")

    if width != 2560 or height != 960:
        print(f"[警告] 视频分辨率为 {width}x{height}，非预期的 2560x960，"
              f"仍按中线切割（左半 {width // 2}x{height}，右半 {width - width // 2}x{height}）")

    mid = width // 2
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        left_img = frame[:, :mid]
        right_img = frame[:, mid:]

        fname = f"{frame_idx:06d}.png"
        cv2.imwrite(os.path.join(left_dir, fname), left_img)
        cv2.imwrite(os.path.join(right_dir, fname), right_img)

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"已处理 {frame_idx}/{total_frames} 帧...")

    cap.release()
    print(f"完成! 共提取 {frame_idx} 帧，保存至 {left_dir} 和 {right_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将双目拼接视频逐帧切割为左右图像")
    parser.add_argument("video", help="输入视频文件路径")
    parser.add_argument("-o", "--output", default="output", help="输出目录 (默认: output)")
    args = parser.parse_args()

    split_stereo_video(args.video, args.output)