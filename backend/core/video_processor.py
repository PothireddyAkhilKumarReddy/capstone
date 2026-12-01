"""
PoseTrust — Video Processing Module
Provides zero-skip sequential streaming and configurable sampling for videos of any length & FPS.
"""

import cv2
import numpy as np
from typing import Iterator, List, Tuple


def get_video_info(video_path: str) -> dict:
    """Get basic video metadata."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {}

    info = {
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": round(float(cap.get(cv2.CAP_PROP_FPS) or 0), 2),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "duration_seconds": 0,
    }
    if info["fps"] > 0:
        info["duration_seconds"] = round(info["total_frames"] / info["fps"], 2)

    cap.release()
    return info


def iter_video_frames(
    video_path: str,
    sampling_mode: str = "all",
    target_fps: float = 2.0,
    max_frames: int = 16,
) -> Iterator[Tuple[int, float, int, np.ndarray]]:
    """
    Stream frames sequentially from disk with zero RAM accumulation.

    Args:
        video_path: Path to video file
        sampling_mode:
            - 'all': Inspect EVERY frame sequentially (0 frames skipped, any length/FPS)
            - 'fps': Sample evenly at target_fps across the full video
            - 'auto': Adaptive (~2 FPS <=15s, ~1 FPS <=60s, up to 90 frames >60s)
            - 'fixed': Exact max_frames evenly spaced
        target_fps: Target rate when sampling_mode == 'fps'
        max_frames: Frame count when sampling_mode == 'fixed'

    Yields:
        (zero_based_frame_idx, timestamp_sec, estimated_total_frames, frame_bgr)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    try:
        if sampling_mode == "all" or total_frames <= 0:
            idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                ts = round(idx / fps, 3) if fps > 0 else float(idx)
                yield idx, ts, max(total_frames, idx + 1), frame
                idx += 1
            return

        duration_sec = total_frames / fps if fps > 0 else total_frames / 30.0

        if sampling_mode == "fps":
            desired = max(1, int(round(duration_sec * target_fps)))
            num_samples = min(total_frames, desired)
        elif sampling_mode == "fixed":
            num_samples = min(total_frames, max(1, max_frames))
        else:
            if duration_sec <= 15:
                desired = max(12, int(round(duration_sec * 2.0)))
            elif duration_sec <= 60:
                desired = int(round(duration_sec * 1.0))
            else:
                desired = min(90, max(45, int(round(duration_sec * 0.5))))
            num_samples = min(total_frames, desired)

        target_indices = set(np.linspace(0, total_frames - 1, num_samples, dtype=int).tolist())
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx in target_indices:
                ts = round(idx / fps, 3) if fps > 0 else float(idx)
                yield idx, ts, total_frames, frame
            idx += 1
    finally:
        cap.release()


def extract_frames(
    video_path: str,
    max_frames: int = 30,
    uniform: bool = True,
    sampling_mode: str = "all",
    target_fps: float = 2.0,
) -> Tuple[List[np.ndarray], float, int, List[float]]:
    """Collect frames into a list (for small utilities)."""
    info = get_video_info(video_path)
    frames, timestamps = [], []
    for _, ts, _, frame in iter_video_frames(
        video_path, sampling_mode=sampling_mode, target_fps=target_fps, max_frames=max_frames
    ):
        frames.append(frame)
        timestamps.append(ts)
    return frames, info.get("fps", 30.0), info.get("total_frames", len(frames)), timestamps
