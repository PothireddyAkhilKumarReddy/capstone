"""
PoseTrust — Video Processing Module
Extracts frames from video files for analysis.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Callable


def extract_frames(
    video_path: str,
    max_frames: int = 30,
    uniform: bool = True,
) -> Tuple[List[np.ndarray], float, int]:
    """
    Extract frames from a video file.

    Args:
        video_path: Path to the video file
        max_frames: Maximum number of frames to extract
        uniform: If True, sample uniformly; otherwise take first N frames

    Returns:
        (frames, fps, total_frame_count)
        frames: List of BGR numpy arrays
        fps: Frames per second
        total_frame_count: Total frames in video
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    if total_frames <= 0:
        # Try reading frames manually
        frames = []
        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        return frames, fps, len(frames)

    # Determine which frames to sample
    if uniform and total_frames > max_frames:
        indices = np.linspace(0, total_frames - 1, max_frames, dtype=int)
    else:
        indices = list(range(min(total_frames, max_frames)))

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(frame)

    cap.release()
    return frames, fps, total_frames


def get_video_info(video_path: str) -> dict:
    """Get basic video metadata."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {}

    info = {
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "duration_seconds": 0,
    }
    if info["fps"] > 0:
        info["duration_seconds"] = round(info["total_frames"] / info["fps"], 2)

    cap.release()
    return info
