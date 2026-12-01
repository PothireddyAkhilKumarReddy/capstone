"""
PoseTrust — Multimodal Forensic Detector Pipeline
Supports zero-skip sequential streaming across videos of any length and FPS:
  1. Sequential frame streaming (no raw frame list in RAM)
  2. Batched EfficientNet-B0 inference
  3. 128x128 Hann-windowed 2D FFT spectral analysis
  4. Optional ViT-B/16 spatial features (768-dim)
  5. Whole-body pose estimation (RTMW / MediaPipe) + temporal dynamics
  6. Audio & lip-voice sync analysis
  7. Peak-suspicious-frame Grad-CAM & multimodal fusion
"""

import heapq
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np

from .face_detector import detect_faces
from .deepfake_model import load_model, predict_faces_batch, preprocess_face, get_device
from .gradcam import generate_gradcam_heatmap
from .video_processor import iter_video_frames, get_video_info
from .fft_analyzer import compute_fft_features
from .vit_extractor import extract_vit_features
from .pose_estimator import WholeBodyPoseAnalyzer
from .audio_analyzer import analyze_audio_and_sync
from .ai_gen_detector import predict_ai_generated_rgb
from .fusion import fuse_modalities

STORAGE_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "storage" / "artifacts"
STORAGE_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


class DeepfakeDetector:
    """Multimodal deepfake detection orchestrator."""

    def __init__(self, model_path: str = None) -> None:
        self.model = load_model(model_path)
        self.device = get_device()
        self.pose_analyzer = WholeBodyPoseAnalyzer()

    def _save_rgb_artifact(self, evidence_id: str, filename: str, rgb_img: np.ndarray) -> str:
        out_dir = STORAGE_ARTIFACTS_DIR / evidence_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename
        bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_path), bgr)
        return f"/artifacts/{evidence_id}/{filename}"

    def _compute_suspicious_intervals(
        self, scores: List[float], timestamps: List[float], threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        intervals: List[Dict[str, Any]] = []
        start_idx: Optional[int] = None
        for idx, sc in enumerate(scores):
            if sc >= threshold and start_idx is None:
                start_idx = idx
            elif sc < threshold and start_idx is not None:
                intervals.append({
                    "start_frame": start_idx + 1,
                    "end_frame": idx,
                    "start_sec": timestamps[start_idx] if start_idx < len(timestamps) else start_idx,
                    "end_sec": timestamps[idx - 1] if idx - 1 < len(timestamps) else idx - 1,
                    "peak_score": round(max(scores[start_idx:idx]), 4),
                })
                start_idx = None
        if start_idx is not None:
            intervals.append({
                "start_frame": start_idx + 1,
                "end_frame": len(scores),
                "start_sec": timestamps[start_idx] if start_idx < len(timestamps) else start_idx,
                "end_sec": timestamps[-1] if timestamps else len(scores),
                "peak_score": round(max(scores[start_idx:]), 4),
            })
        return intervals[:20]

    def analyze_media(
        self,
        file_path: str,
        evidence_id: str,
        is_video: bool,
        options: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[Callable[[int, str, str], None]] = None,
    ) -> Dict[str, Any]:
        """Run streaming zero-skip or configured multimodal analysis."""
        start_time = time.time()
        opts = options or {}
        sampling_mode = str(opts.get("sampling_mode", "all"))
        target_fps = float(opts.get("target_fps", 2.0))
        max_frames = int(opts.get("max_frames", 16))
        enable_fft = bool(opts.get("enable_fft", True))
        enable_vit = bool(opts.get("enable_vit", False))
        enable_pose = bool(opts.get("enable_pose", True))
        enable_audio = bool(opts.get("enable_audio", True))
        enable_gradcam = bool(opts.get("enable_gradcam", True))
        enable_ai_gen = bool(opts.get("enable_ai_gen", True))

        def notify(pct: int, stage: str, msg: str) -> None:
            if progress_callback:
                progress_callback(pct, stage, msg)

        notify(5, "frame_extraction", "Inspecting media stream & metadata...")
        if is_video:
            video_meta = get_video_info(file_path)
            frame_iter = iter_video_frames(
                file_path,
                sampling_mode=sampling_mode,
                target_fps=target_fps,
                max_frames=max_frames,
            )
        else:
            img = cv2.imread(file_path)
            if img is None:
                raise ValueError(f"Cannot read image: {file_path}")
            video_meta = {
                "width": img.shape[1],
                "height": img.shape[0],
                "total_frames": 1,
                "fps": 0,
                "duration_seconds": 0,
            }
            frame_iter = iter([(0, 0.0, 1, img)])

        # Streaming state
        frame_scores: List[float] = []
        has_face_flags: List[bool] = []
        frame_timestamps: List[float] = []
        spectral_scores: List[float] = []
        mouth_motion_scores: List[float] = []
        lip_mar_series: List[Optional[float]] = []
        prev_mouth: Optional[np.ndarray] = None
        extracted_poses: List[Optional[Dict[str, Any]]] = []

        # Batch buffer for EfficientNet-B0
        BATCH_SIZE = 32
        pending_faces: List[Tuple[int, int, np.ndarray, List[int]]] = []  # (frame_list_idx, orig_idx, primary_face_rgb, box)
        batch_face_crops: List[np.ndarray] = []
        batch_face_counts: List[Tuple[int, int]] = []  # (frame_list_idx, num_faces)

        # Keep up to 6 key face crops (initial + highest-score suspicious frames)
        top_key_heap: List[Tuple[float, int, np.ndarray, List[int]]] = []
        initial_fft_saved = 0
        fft_artifacts: List[Dict[str, Any]] = []
        fft_summaries: List[Dict[str, Any]] = []
        ai_gen_scores: List[float] = []
        vit_dim = 0
        total_faces = 0
        processed_count = 0

        # Run whole-body pose at ~5 FPS keyframes (up to ~120 samples) while scanning 100% of faces
        src_fps = float(video_meta.get("fps") or 30.0) if is_video else 1.0
        est_frames = int(video_meta.get("total_frames") or 0) if is_video else 1
        if not is_video or sampling_mode != "all" or est_frames <= 24:
            pose_stride = 1
        else:
            pose_stride = max(1, int(round(src_fps / 5.0)), est_frames // 120 if est_frames > 120 else 1)

        ai_stride = max(1, est_frames // 4) if is_video and est_frames > 4 else 1

        def flush_batch() -> None:
            nonlocal top_key_heap
            if not batch_face_crops:
                return
            probs = predict_faces_batch(batch_face_crops)
            cursor = 0
            for frame_list_idx, num_f in batch_face_counts:
                frame_probs = probs[cursor: cursor + num_f]
                cursor += num_f
                f_score = round(float(np.mean(frame_probs)), 4)
                frame_scores[frame_list_idx] = f_score

            # Update top suspicious faces heap using true original video frame index
            for frame_list_idx, f_orig_idx, primary_face, box in pending_faces:
                sc = frame_scores[frame_list_idx]
                item = (sc, -f_orig_idx, primary_face, box)
                if len(top_key_heap) < 6:
                    heapq.heappush(top_key_heap, item)
                elif sc > top_key_heap[0][0]:
                    heapq.heapreplace(top_key_heap, item)

            pending_faces.clear()
            batch_face_crops.clear()
            batch_face_counts.clear()

        scan_label = "Zero-skip scan" if (not is_video or sampling_mode == "all") else f"Sampled scan ({sampling_mode})"

        for orig_idx, ts, est_total, frame in frame_iter:
            frame_list_idx = len(frame_scores)
            processed_count += 1
            frame_timestamps.append(ts)
            frame_scores.append(0.0)
            has_face_flags.append(False)

            if processed_count == 1 or processed_count % 10 == 0:
                pct = 10 + int(min(processed_count / max(est_total, 1), 1.0) * 65)
                notify(
                    pct,
                    "visual_analysis",
                    f"{scan_label}: frame {processed_count}/{est_total} ({ts:.1f}s)...",
                )

            # Face detection
            faces, boxes = detect_faces(frame, return_boxes=True)
            if faces:
                has_face_flags[frame_list_idx] = True
                total_faces += len(faces)
                primary_face = faces[0]

                batch_face_crops.extend(faces)
                batch_face_counts.append((frame_list_idx, len(faces)))
                pending_faces.append((frame_list_idx, orig_idx, primary_face, list(boxes[0]) if boxes else []))

                # Mouth motion energy for lip-voice sync fallback
                mouth_roi = cv2.cvtColor(primary_face[130:210, 60:164], cv2.COLOR_RGB2GRAY).astype(np.float32)
                if prev_mouth is not None:
                    mouth_motion_scores.append(float(np.mean(np.abs(mouth_roi - prev_mouth))))
                else:
                    mouth_motion_scores.append(0.0)
                prev_mouth = mouth_roi

                # 2D FFT spectral features
                if enable_fft:
                    _, fft_sum, spec_rgb = compute_fft_features(primary_face)
                    spectral_scores.append(fft_sum["spectral_anomaly_score"])
                    if initial_fft_saved < 4:
                        initial_fft_saved += 1
                        fft_summaries.append({"frame_idx": orig_idx + 1, **fft_sum})
                        spec_url = self._save_rgb_artifact(evidence_id, f"fft_{orig_idx + 1}.png", spec_rgb)
                        fft_artifacts.append({"frame_idx": orig_idx + 1, "url": spec_url, **fft_sum})

                if enable_vit and vit_dim == 0:
                    v_feat = extract_vit_features(primary_face)
                    if v_feat is not None:
                        vit_dim = int(v_feat.shape[0])
            else:
                mouth_motion_scores.append(0.0)

            # Streaming pose keyframes (~5 FPS) storing compact coords & frame_idx; lip MAR preserves timeline length
            if enable_pose:
                if frame_list_idx == 0 or (frame_list_idx % pose_stride == 0):
                    p_res = self.pose_analyzer.extract_frame_pose(frame)
                    if p_res is not None:
                        p_res["frame_idx"] = orig_idx + 1
                    extracted_poses.append(p_res)
                    lip_mar_series.append(p_res.get("mouth_mar") if p_res else None)
                else:
                    lip_mar_series.append(None)

            # Full-frame AI diffusion check on unmodified >=192px frames (representative keyframes, max 4)
            if enable_ai_gen and (processed_count == 1 or (processed_count - 1) % ai_stride == 0) and len(ai_gen_scores) < 4:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ai_sc = predict_ai_generated_rgb(frame_rgb)
                if ai_sc is not None:
                    ai_gen_scores.append(ai_sc)

            if len(batch_face_crops) >= BATCH_SIZE:
                flush_batch()

        flush_batch()

        if processed_count == 0:
            raise ValueError("No frames could be decoded from the uploaded video.")

        # Generate Face & Grad-CAM artifacts for the top key/suspicious frames
        face_artifacts: List[Dict[str, Any]] = []
        heatmap_artifacts: List[Dict[str, Any]] = []
        sorted_keys = sorted(top_key_heap, key=lambda x: -x[1])  # chronological by frame idx
        for sc, neg_idx, face_rgb, box in sorted_keys:
            f_idx = -neg_idx + 1
            face_url = self._save_rgb_artifact(evidence_id, f"face_{f_idx}.png", face_rgb)
            face_artifacts.append({
                "frame_idx": f_idx,
                "url": face_url,
                "score": round(sc, 4),
                "box": box,
            })
            if enable_gradcam:
                face_tensor = preprocess_face(face_rgb)
                hm_rgb = generate_gradcam_heatmap(self.model, face_rgb, face_tensor, self.device)
                hm_url = self._save_rgb_artifact(evidence_id, f"gradcam_{f_idx}.png", hm_rgb)
                heatmap_artifacts.append({
                    "frame_idx": f_idx,
                    "url": hm_url,
                    "score": round(sc, 4),
                })

        # Compute visual metrics accurately across all frames that had faces
        face_frame_scores = [sc for sc, has_f in zip(frame_scores, has_face_flags) if has_f]
        if face_frame_scores:
            mean_visual = float(np.mean(face_frame_scores))
            peak_visual = float(np.max(face_frame_scores))
            k = max(1, int(np.ceil(len(face_frame_scores) * 0.10)))
            top_k_visual = float(np.mean(sorted(face_frame_scores, reverse=True)[:k]))
            effnet_score = round(0.65 * mean_visual + 0.35 * top_k_visual, 4) if len(face_frame_scores) >= 5 else round(mean_visual, 4)
        else:
            peak_visual = 0.0
            effnet_score = None

        ai_gen_score = round(float(np.max(ai_gen_scores)), 4) if ai_gen_scores else None

        # Combine Celeb-DF face-swap score & AI-diffusion score via Noisy-OR
        if effnet_score is not None and ai_gen_score is not None:
            visual_score = round(1.0 - (1.0 - effnet_score) * (1.0 - ai_gen_score), 4)
            peak_visual = max(peak_visual, ai_gen_score)
        elif effnet_score is not None:
            visual_score = effnet_score
        else:
            visual_score = ai_gen_score

        spectral_score = round(float(np.mean(spectral_scores)), 4) if spectral_scores else None

        # ── Pose Temporal Dynamics Summary ────────────────────────────────────
        pose_result: Dict[str, Any] = {"available": False, "pose_anomaly_score": None}
        if enable_pose:
            notify(78, "pose_estimation", "Summarizing whole-body temporal pose dynamics...")
            pose_result = self.pose_analyzer.summarize_sequence(extracted_poses)

        # ── Audio & Lip-Voice Synchronization ─────────────────────────────────
        audio_result: Dict[str, Any] = {"available": False, "audio_anomaly_score": None}
        if is_video and enable_audio:
            notify(86, "audio_sync", "Running Wav2Vec2 speech forensics & lip-voice sync...")
            audio_result = analyze_audio_and_sync(
                file_path,
                mouth_motion_scores=mouth_motion_scores,
                lip_mar_series=lip_mar_series if lip_mar_series else None,
                fps=float(video_meta.get("fps") or 30.0),
            )

        # ── Cross-Modal Fusion ────────────────────────────────────────────────
        notify(94, "multimodal_fusion", "Fusing multimodal evidence & computing chain-of-custody...")
        fusion_out = fuse_modalities(
            faces_detected=total_faces,
            visual_score=visual_score,
            spectral_score=spectral_score,
            pose_score=pose_result.get("pose_anomaly_score"),
            audio_score=audio_result.get("audio_anomaly_score"),
            ai_gen_score=ai_gen_score,
            voice_fake_score=audio_result.get("voice_deepfake_score"),
            lip_sync_score=audio_result.get("lip_sync_score"),
        )

        elapsed = round(time.time() - start_time, 2)
        fake_frame_count = sum(1 for s in frame_scores if s >= 0.5)
        suspicious_intervals = self._compute_suspicious_intervals(frame_scores, frame_timestamps, 0.5)

        return {
            "evidence_id": evidence_id,
            "media_type": "video" if is_video else "image",
            "video_metadata": video_meta,
            "outcome": fusion_out["outcome"],
            "overall_fake_probability": fusion_out["overall_fake_probability"],
            "peak_fake_probability": round(peak_visual, 4),
            "confidence": fusion_out["confidence"],
            "modality_weights": fusion_out["modality_weights"],
            "modality_scores": {
                "visual": visual_score,
                "effnet_faceswap": effnet_score,
                "ai_diffusion": ai_gen_score,
                "spectral": spectral_score,
                "pose": pose_result.get("pose_anomaly_score"),
                "audio": audio_result.get("audio_anomaly_score"),
            },
            "faces_detected": total_faces,
            "frames_analyzed": processed_count,
            "fake_frame_count": fake_frame_count,
            "frame_scores": frame_scores,
            "frame_timestamps": frame_timestamps,
            "suspicious_intervals": suspicious_intervals,
            "sampling_mode": sampling_mode if is_video else "single_image",
            "face_artifacts": face_artifacts,
            "heatmap_artifacts": heatmap_artifacts,
            "fft_analysis": {
                "enabled": enable_fft,
                "feature_dim": 312,
                "vit_feature_dim": vit_dim,
                "fusion_feature_dim": (vit_dim + 312) if vit_dim else 312,
                "artifacts": fft_artifacts,
                "summary": fft_summaries[0] if fft_summaries else None,
            },
            "pose_analysis": pose_result,
            "audio_analysis": audio_result,
            "analysis_time_seconds": elapsed,
            "models_used": {
                "visual_classifier": "EfficientNet-B0 (Celeb-DF Face-Swap)",
                "ai_diffusion": "buildborderless/CommunityForensics-DeepfakeDet-ViT" if ai_gen_score is not None else "Skipped (<192px) / Disabled",
                "face_detector": "MTCNN / OpenCV Haar",
                "spectral": "2D FFT (128x128 Hann, 312-dim)" if enable_fft else "Disabled",
                "spatial_features": "ViT-B/16 (768-dim)" if vit_dim else "Disabled",
                "pose": pose_result.get("backend", "Disabled"),
                "audio": audio_result.get("audio_model", "Disabled") if audio_result.get("available") else "Unavailable / N/A",
                "explainability": "Grad-CAM (Peak Suspicious Frames)" if enable_gradcam else "Disabled",
            },
        }
