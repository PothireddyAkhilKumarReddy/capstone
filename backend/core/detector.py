"""
PoseTrust — Main Detector Pipeline
Orchestrates face detection → classification → explainability.
"""

import time
import cv2
import numpy as np
from typing import Callable, Optional

from .face_detector import detect_faces
from .deepfake_model import load_model, predict_face, preprocess_face, get_device
from .gradcam import generate_gradcam_heatmap
from .video_processor import extract_frames


class DeepfakeDetector:
    """Main deepfake detection pipeline."""

    def __init__(self, model_path: str = None):
        self.model = load_model(model_path)
        self.device = get_device()

    def analyze_image(self, image_path: str) -> dict:
        """
        Analyze a single image for deepfake manipulation.

        Returns:
            Analysis results dict
        """
        start_time = time.time()

        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")

        # Detect faces
        faces, boxes = detect_faces(img, return_boxes=True)

        if not faces:
            return {
                "overall_fake_probability": 0.0,
                "faces_detected": 0,
                "frames_analyzed": 1,
                "fake_frame_count": 0,
                "frame_scores": [0.0],
                "heatmap_images": [],
                "face_images": [],
                "analysis_time_seconds": round(time.time() - start_time, 2),
            }

        # Classify each face
        scores = []
        face_images = []
        heatmap_images = []

        for face_rgb in faces:
            # Predict
            fake_prob = predict_face(face_rgb)
            scores.append(fake_prob)

            # GradCAM
            face_tensor = preprocess_face(face_rgb)
            heatmap = generate_gradcam_heatmap(
                self.model, face_rgb, face_tensor, self.device
            )

            face_images.append({"image": face_rgb, "score": round(fake_prob, 4)})
            heatmap_images.append({"image": heatmap, "frame_idx": 1})

        overall_score = float(np.mean(scores))

        return {
            "overall_fake_probability": round(overall_score, 4),
            "faces_detected": len(faces),
            "frames_analyzed": 1,
            "fake_frame_count": 1 if overall_score > 0.5 else 0,
            "frame_scores": [round(overall_score, 4)],
            "heatmap_images": heatmap_images,
            "face_images": face_images,
            "analysis_time_seconds": round(time.time() - start_time, 2),
        }

    def analyze_video(
        self,
        video_path: str,
        max_frames: int = 30,
        progress_callback: Optional[Callable] = None,
    ) -> dict:
        """
        Analyze a video for deepfake manipulation frame-by-frame.

        Args:
            video_path: Path to video file
            max_frames: Max frames to sample
            progress_callback: fn(progress_0_to_1, message_str)

        Returns:
            Analysis results dict
        """
        start_time = time.time()

        # Extract frames
        if progress_callback:
            progress_callback(0.05, "🎥 Extracting frames from video...")

        frames, fps, total_frames = extract_frames(video_path, max_frames)

        if not frames:
            raise ValueError("No frames could be extracted from the video.")

        frame_scores = []
        all_face_images = []
        all_heatmaps = []
        total_faces = 0

        for i, frame in enumerate(frames):
            if progress_callback:
                pct = (i + 1) / len(frames)
                progress_callback(
                    pct * 0.9,
                    f"🔍 Analyzing frame {i + 1}/{len(frames)}..."
                )

            # Detect faces in this frame
            faces, boxes = detect_faces(frame, return_boxes=True)

            if not faces:
                frame_scores.append(0.0)
                continue

            total_faces += len(faces)

            # Classify each face
            face_scores = []
            for face_rgb in faces:
                fake_prob = predict_face(face_rgb)
                face_scores.append(fake_prob)

            frame_score = float(np.mean(face_scores))
            frame_scores.append(frame_score)

            # Save images for first few key frames
            if len(all_face_images) < 6:
                for j, face_rgb in enumerate(faces):
                    face_tensor = preprocess_face(face_rgb)
                    heatmap = generate_gradcam_heatmap(
                        self.model, face_rgb, face_tensor, self.device
                    )
                    all_face_images.append({
                        "image": face_rgb,
                        "score": round(face_scores[j], 4),
                    })
                    all_heatmaps.append({
                        "image": heatmap,
                        "frame_idx": i + 1,
                    })

        overall_score = float(np.mean(frame_scores)) if frame_scores else 0.0
        fake_count = sum(1 for s in frame_scores if s > 0.5)

        return {
            "overall_fake_probability": round(overall_score, 4),
            "faces_detected": total_faces,
            "frames_analyzed": len(frames),
            "fake_frame_count": fake_count,
            "frame_scores": [round(s, 4) for s in frame_scores],
            "heatmap_images": all_heatmaps,
            "face_images": all_face_images,
            "analysis_time_seconds": round(time.time() - start_time, 2),
        }
