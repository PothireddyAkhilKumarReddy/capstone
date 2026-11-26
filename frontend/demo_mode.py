"""
PoseTrust — Demo Mode
Provides simulated analysis results when the trained model is not yet loaded.
This allows testing the full UI pipeline before training is complete.
"""

import cv2
import numpy as np
import time
import os
from pathlib import Path


def run_demo_analysis(file_path: str, is_video: bool) -> dict:
    """Run a simulated analysis for UI testing."""

    start_time = time.time()
    results = {}

    if is_video:
        results = _demo_video_analysis(file_path)
    else:
        results = _demo_image_analysis(file_path)

    results["analysis_time_seconds"] = round(time.time() - start_time, 2)
    return results


def _demo_image_analysis(file_path: str) -> dict:
    """Simulate image analysis."""
    img = cv2.imread(file_path)
    if img is None:
        return {
            "overall_fake_probability": 0.5,
            "faces_detected": 0,
            "frames_analyzed": 1,
            "fake_frame_count": 0,
            "frame_scores": [0.5],
            "heatmap_images": [],
            "face_images": [],
        }

    h, w = img.shape[:2]

    # Simulate face detection — just use center crop as "face"
    cx, cy = w // 2, h // 2
    face_size = min(h, w) // 3
    x1 = max(0, cx - face_size)
    y1 = max(0, cy - face_size)
    x2 = min(w, cx + face_size)
    y2 = min(h, cy + face_size)
    face_crop = img[y1:y2, x1:x2]

    # Random fake probability for demo
    np.random.seed(hash(file_path) % (2**31))
    fake_prob = np.random.uniform(0.3, 0.9)

    # Generate a fake heatmap overlay
    heatmap = _generate_demo_heatmap(face_crop)

    face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    return {
        "overall_fake_probability": round(float(fake_prob), 4),
        "faces_detected": 1,
        "frames_analyzed": 1,
        "fake_frame_count": 1 if fake_prob > 0.5 else 0,
        "frame_scores": [round(float(fake_prob), 4)],
        "heatmap_images": [{"image": heatmap_rgb, "frame_idx": 1}],
        "face_images": [{"image": face_rgb, "score": round(float(fake_prob), 4)}],
    }


def _demo_video_analysis(file_path: str) -> dict:
    """Simulate video analysis with frame-by-frame scores."""
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        return {
            "overall_fake_probability": 0.5,
            "faces_detected": 0,
            "frames_analyzed": 0,
            "fake_frame_count": 0,
            "frame_scores": [],
            "heatmap_images": [],
            "face_images": [],
        }

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    # Sample every Nth frame (aim for ~20-30 frames)
    sample_interval = max(1, total_frames // 25)
    sampled_frames = list(range(0, total_frames, sample_interval))[:30]

    np.random.seed(hash(file_path) % (2**31))

    # Generate a smooth-ish curve of fake probabilities
    base_prob = np.random.uniform(0.3, 0.8)
    noise = np.random.normal(0, 0.08, len(sampled_frames))
    frame_scores = np.clip(base_prob + noise, 0.01, 0.99).tolist()

    face_images = []
    heatmap_images = []

    for i, frame_idx in enumerate(sampled_frames[:3]):  # Only save first 3
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        face_size = min(h, w) // 3
        x1, y1 = max(0, cx - face_size), max(0, cy - face_size)
        x2, y2 = min(w, cx + face_size), min(h, cy + face_size)
        face_crop = frame[y1:y2, x1:x2]

        if face_crop.size > 0:
            face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            heatmap = _generate_demo_heatmap(face_crop)
            heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

            face_images.append({"image": face_rgb, "score": frame_scores[i]})
            heatmap_images.append({"image": heatmap_rgb, "frame_idx": frame_idx + 1})

    cap.release()

    overall_score = float(np.mean(frame_scores))
    fake_count = sum(1 for s in frame_scores if s > 0.5)

    return {
        "overall_fake_probability": round(overall_score, 4),
        "faces_detected": len(face_images),
        "frames_analyzed": len(sampled_frames),
        "fake_frame_count": fake_count,
        "frame_scores": [round(s, 4) for s in frame_scores],
        "heatmap_images": heatmap_images,
        "face_images": face_images,
    }


def _generate_demo_heatmap(face_img: np.ndarray) -> np.ndarray:
    """Generate a demo GradCAM-style heatmap overlay on a face image."""
    h, w = face_img.shape[:2]

    # Create a gaussian blob as fake heatmap
    y_center = np.random.randint(h // 4, 3 * h // 4)
    x_center = np.random.randint(w // 4, 3 * w // 4)

    y_coords, x_coords = np.mgrid[0:h, 0:w]
    sigma = min(h, w) // 4
    heatmap = np.exp(
        -((x_coords - x_center) ** 2 + (y_coords - y_center) ** 2) / (2 * sigma ** 2)
    )
    heatmap = (heatmap * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Overlay on face
    overlay = cv2.addWeighted(face_img, 0.6, heatmap_colored, 0.4, 0)
    return overlay
