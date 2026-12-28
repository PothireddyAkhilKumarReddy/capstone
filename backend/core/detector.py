"""
PoseTrust — Multimodal Forensic Detector Pipeline (CYBER-05 CP-II)
Supports zero-skip sequential streaming across videos of any length and FPS:
  1. Sequential frame streaming (no raw frame list in RAM)
  2. YuNet (ONNX) / MTCNN / Haar face detection + frame quality checks (blur/sharpness/res/multi-face)
  3. Batched EfficientNet-B0 inference + optional trained ViT+FFT (1,080-d) logistic regression
  4. CommunityForensics ViT full-frame AI-generation detector (>=192px unmodified frames)
  5. 128x128 Hann-windowed 2D FFT spectral analysis (312-dim + spectrum PNG)
  6. Whole-body pose estimation (RTMW Lightweight 133-kp) + 3-panel overlay + PNG/JSON export
  7. Audio (Wav2Vec2) & lag-swept RTMW 20-pt lip-aperture (MAR) sync analysis
  8. 3-panel Grad-CAM (Original | Raw Heatmap | Overlay) targeting Manipulation (class 1)
  9. NT-1/NT-2/NT-4 fail-secure degraded mode + structured telemetry
"""

import heapq
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np

from config import MODELS_DIR, PoseTrustConfig, verify_model_integrity
from .face_detector import compute_frame_quality, detect_faces, get_active_face_detector_name
from .deepfake_model import load_model, predict_faces_batch, preprocess_face, get_device
from .gradcam import generate_gradcam_artifacts
from .video_processor import iter_video_frames, get_video_info
from .fft_analyzer import compute_fft_features
from .vit_extractor import extract_vit_features
from .pose_estimator import WholeBodyPoseAnalyzer
from .audio_analyzer import analyze_audio_and_sync
from .ai_gen_detector import predict_ai_generated_rgb
from .fusion import fuse_modalities
from .metadata_inspector import inspect_media_metadata
from .telemetry import emit_event

STORAGE_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "storage" / "artifacts"
STORAGE_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
VIT_FFT_MODEL_PATH = MODELS_DIR / "vit_fft_fusion.joblib"


def _try_load_vit_fft_classifier():
    """Load optional trained 1,080-dim StandardScaler+LogisticRegression pipeline if present."""
    if not VIT_FFT_MODEL_PATH.exists():
        return None
    try:
        import joblib
        return joblib.load(str(VIT_FFT_MODEL_PATH))
    except Exception:
        return None


class DeepfakeDetector:
    """Multimodal deepfake detection orchestrator."""

    def __init__(self, model_path: str = None) -> None:
        self.integrity = verify_model_integrity()
        self.model = load_model(model_path)
        self.device = get_device()
        self.pose_analyzer = WholeBodyPoseAnalyzer()
        self.vit_fft_clf = _try_load_vit_fft_classifier()

    def _save_rgb_artifact(self, evidence_id: str, filename: str, rgb_img: np.ndarray) -> str:
        out_dir = STORAGE_ARTIFACTS_DIR / evidence_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename
        bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_path), bgr)
        return f"/artifacts/{evidence_id}/{filename}"

    def _save_json_artifact(self, evidence_id: str, filename: str, payload: Dict[str, Any]) -> str:
        out_dir = STORAGE_ARTIFACTS_DIR / evidence_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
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
        """Run streaming zero-skip or configured multimodal analysis with quality & degraded-mode gates."""
        start_time = time.time()
        opts = options or {}
        sampling_mode = str(opts.get("sampling_mode", "all"))
        target_fps = float(opts.get("target_fps", 2.0))
        max_frames = int(opts.get("max_frames", 16))
        enable_fft = bool(opts.get("enable_fft", True))
        enable_vit = bool(opts.get("enable_vit", True))
        enable_pose = bool(opts.get("enable_pose", True))
        enable_audio = bool(opts.get("enable_audio", True))
        enable_gradcam = bool(opts.get("enable_gradcam", True))
        enable_ai_gen = bool(opts.get("enable_ai_gen", True))

        # Re-check integrity at analysis time only if already flagged degraded
        if not self.integrity.get("verified", True):
            self.integrity = verify_model_integrity()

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
        best_pose_sample: Optional[Tuple[int, int, np.ndarray, Dict[str, Any]]] = None  # (detected, orig_idx, frame_bgr, pose)

        # Quality-check metrics (Slides 5 & 13 + NT-2)
        sharpness_values: List[float] = []
        low_res_frames = 0
        blurry_frames = 0
        multi_face_frames = 0
        no_face_frames = 0

        # Batch buffer for EfficientNet-B0
        BATCH_SIZE = 32
        pending_faces: List[Tuple[int, int, np.ndarray, List[int]]] = []
        batch_face_crops: List[np.ndarray] = []
        batch_face_counts: List[Tuple[int, int]] = []

        top_key_heap: List[Tuple[float, int, np.ndarray, List[int]]] = []
        initial_fft_saved = 0
        fft_artifacts: List[Dict[str, Any]] = []
        fft_summaries: List[Dict[str, Any]] = []
        ai_gen_scores: List[float] = []
        vit_fft_scores: List[float] = []
        vit_dim = 0
        total_faces = 0
        processed_count = 0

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

            faces, boxes = detect_faces(frame, return_boxes=True)

            # Frame quality assessment on the RAW unresized face bounding box (scale-invariant
            # and avoids bilinear smoothing of distant small faces or smooth 1080p bokeh walls).
            if processed_count == 1 or processed_count % 5 == 0 or not is_video:
                fh, fw = frame.shape[:2]
                if faces and boxes:
                    bx1, by1, bx2, by2 = [int(v) for v in boxes[0]]
                    raw_face = frame[max(0, by1):min(fh, by2), max(0, bx1):min(fw, bx2)]
                    q_img = raw_face if raw_face.size > 0 else cv2.cvtColor(faces[0], cv2.COLOR_RGB2BGR)
                    q_sh = compute_frame_quality(
                        q_img,
                        min_sharpness=PoseTrustConfig.min_sharpness_laplacian,
                        min_side=PoseTrustConfig.min_reliable_side,
                    )
                    sharpness_values.append(q_sh["sharpness"])
                    if min(fh, fw) < PoseTrustConfig.min_reliable_side:
                        low_res_frames += 1
                    if q_sh["is_blurry"]:
                        blurry_frames += 1
                else:
                    if fw > 320:
                        q_img = cv2.resize(frame, (320, max(1, int(fh * 320 / fw))), interpolation=cv2.INTER_AREA)
                    else:
                        q_img = frame
                    q_sh = compute_frame_quality(
                        q_img,
                        min_sharpness=PoseTrustConfig.min_sharpness_laplacian,
                        min_side=PoseTrustConfig.min_reliable_side,
                    )
                    sharpness_values.append(q_sh["sharpness"])
                    if min(fh, fw) < PoseTrustConfig.min_reliable_side:
                        low_res_frames += 1
                    if q_sh["is_blurry"]:
                        blurry_frames += 1

            if faces:
                has_face_flags[frame_list_idx] = True
                total_faces += len(faces)
                if len(faces) > 1:
                    multi_face_frames += 1
                primary_face = faces[0]

                batch_face_crops.extend(faces)
                batch_face_counts.append((frame_list_idx, len(faces)))
                pending_faces.append((frame_list_idx, orig_idx, primary_face, list(boxes[0]) if boxes else []))

                # Mouth motion fallback for lip-voice sync
                mouth_roi = cv2.cvtColor(primary_face[130:210, 60:164], cv2.COLOR_RGB2GRAY).astype(np.float32)
                if prev_mouth is not None:
                    mouth_motion_scores.append(float(np.mean(np.abs(mouth_roi - prev_mouth))))
                else:
                    mouth_motion_scores.append(0.0)
                prev_mouth = mouth_roi

                # 2D FFT spectral features
                fft_vec = None
                if enable_fft or (self.vit_fft_clf is not None and enable_vit):
                    fft_vec, fft_sum, spec_rgb = compute_fft_features(primary_face)
                    if enable_fft:
                        spectral_scores.append(fft_sum["spectral_anomaly_score"])
                        if initial_fft_saved < 4:
                            initial_fft_saved += 1
                            fft_summaries.append({"frame_idx": orig_idx + 1, **fft_sum})
                            spec_url = self._save_rgb_artifact(evidence_id, f"fft_{orig_idx + 1}.png", spec_rgb)
                            fft_artifacts.append({"frame_idx": orig_idx + 1, "url": spec_url, **fft_sum})

                # Optional ViT-B/16 embedding & trained 1,080-dim fusion classifier
                if (enable_vit or self.vit_fft_clf is not None) and len(vit_fft_scores) < 4 and (vit_dim == 0 or self.vit_fft_clf is not None):
                    if processed_count == 1 or processed_count % ai_stride == 0:
                        v_feat = extract_vit_features(primary_face)
                        if v_feat is not None:
                            vit_dim = int(v_feat.shape[0])
                            if self.vit_fft_clf is not None and fft_vec is not None:
                                try:
                                    fused_1080 = np.concatenate([v_feat, fft_vec]).reshape(1, -1)
                                    proba = self.vit_fft_clf.predict_proba(fused_1080)[0]
                                    vit_fft_scores.append(float(proba[1] if len(proba) > 1 else proba[0]))
                                except Exception:
                                    pass
            else:
                no_face_frames += 1
                mouth_motion_scores.append(0.0)

            # Streaming pose keyframes (~5 FPS)
            if enable_pose:
                if frame_list_idx == 0 or (frame_list_idx % pose_stride == 0):
                    p_res = self.pose_analyzer.extract_frame_pose(frame)
                    if p_res is not None:
                        p_res["frame_idx"] = orig_idx + 1
                        det_cnt = int(p_res.get("coverage", {}).get("total_detected", 0))
                        if best_pose_sample is None or det_cnt > best_pose_sample[0]:
                            best_pose_sample = (det_cnt, orig_idx + 1, frame.copy(), p_res)
                    extracted_poses.append(p_res)
                    lip_mar_series.append(p_res.get("mouth_mar") if p_res else None)
                else:
                    lip_mar_series.append(None)

            # Unmodified full-frame AI-generation check (CommunityForensics ViT, >=192px)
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

        # Save 3-panel Face / Raw Grad-CAM Heatmap / Attribution Overlay artifacts
        face_artifacts: List[Dict[str, Any]] = []
        heatmap_artifacts: List[Dict[str, Any]] = []
        sorted_keys = sorted(top_key_heap, key=lambda x: -x[1])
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
                raw_hm_rgb, overlay_hm_rgb = generate_gradcam_artifacts(self.model, face_rgb, face_tensor, self.device)
                raw_url = self._save_rgb_artifact(evidence_id, f"gradcam_map_{f_idx}.png", raw_hm_rgb)
                hm_url = self._save_rgb_artifact(evidence_id, f"gradcam_{f_idx}.png", overlay_hm_rgb)
                heatmap_artifacts.append({
                    "frame_idx": f_idx,
                    "url": hm_url,
                    "raw_url": raw_url,
                    "score": round(sc, 4),
                })

        # Compute visual metrics across frames with faces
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
        vit_fft_score = round(float(np.mean(vit_fft_scores)), 4) if vit_fft_scores else None

        if effnet_score is not None and ai_gen_score is not None:
            visual_score = round(1.0 - (1.0 - effnet_score) * (1.0 - ai_gen_score), 4)
            peak_visual = max(peak_visual, ai_gen_score)
        elif effnet_score is not None:
            visual_score = effnet_score
        else:
            visual_score = ai_gen_score

        spectral_score = round(float(np.mean(spectral_scores)), 4) if spectral_scores else None

        # ── Pose Temporal Dynamics + 3-Panel Overlay Export ───────────────────
        pose_result: Dict[str, Any] = {"available": False, "pose_anomaly_score": None}
        if enable_pose:
            notify(78, "pose_estimation", "Summarizing whole-body temporal pose dynamics...")
            pose_result = self.pose_analyzer.summarize_sequence(extracted_poses)
            if best_pose_sample is not None:
                _, pose_f_idx, pose_bgr, pose_dict = best_pose_sample
                panels = self.pose_analyzer.render_pose_panels(pose_bgr, pose_dict)
                if panels is not None:
                    pose_result["frame_idx"] = pose_f_idx
                    pose_result["orig_url"] = self._save_rgb_artifact(evidence_id, "pose_orig.png", panels["original"])
                    pose_result["overlay_url"] = self._save_rgb_artifact(evidence_id, "pose_overlay.png", panels["overlay"])
                    pose_result["skeleton_url"] = self._save_rgb_artifact(evidence_id, "pose_skeleton.png", panels["skeleton"])
                    pose_result["json_url"] = self._save_json_artifact(evidence_id, "pose_landmarks.json", {
                        "evidence_id": evidence_id,
                        "frame_idx": pose_f_idx,
                        "backend": pose_result.get("backend"),
                        "coverage": pose_dict.get("coverage"),
                        "keypoints_norm": pose_dict.get("keypoints_norm"),
                        "edges": pose_result.get("edges"),
                    })

        # ── Audio & Lip-Voice Synchronization ─────────────────────────────────
        audio_result: Dict[str, Any] = {"available": False, "audio_anomaly_score": None}
        if is_video and enable_audio:
            notify(86, "audio_sync", "Running Wav2Vec2 speech forensics & lip-voice sync...")
            spec_dir = STORAGE_ARTIFACTS_DIR / evidence_id
            spec_dir.mkdir(parents=True, exist_ok=True)
            spec_file = spec_dir / "audio_spectrogram.png"
            audio_result = analyze_audio_and_sync(
                file_path,
                mouth_motion_scores=mouth_motion_scores,
                lip_mar_series=lip_mar_series if lip_mar_series else None,
                fps=float(video_meta.get("fps") or 30.0),
                spectrogram_out_path=str(spec_file),
            )
            if audio_result.get("available") and audio_result.get("has_spectrogram") and spec_file.exists():
                audio_result["spectrogram_url"] = f"/artifacts/{evidence_id}/audio_spectrogram.png"

        # ── Supporting Metadata / EXIF / C2PA Inspection ──────────────────────
        metadata_info = inspect_media_metadata(file_path, is_video=is_video)

        # ── Frame Quality & NT-1/NT-2/NT-4 Degraded-Mode Evaluation ───────────
        checked_q = max(len(sharpness_values), 1)
        mean_sharpness = round(float(np.mean(sharpness_values)), 2) if sharpness_values else 0.0
        low_res_ratio = low_res_frames / checked_q
        blurry_ratio = blurry_frames / checked_q

        degraded_reasons: List[str] = []
        if not self.integrity.get("verified", True) and PoseTrustConfig.strict_model_integrity:
            degraded_reasons.extend(self.integrity.get("issues", ["Model integrity verification failed."]))
        if low_res_ratio >= 0.5:
            degraded_reasons.append(
                f"Low resolution ({video_meta.get('width', 0)}×{video_meta.get('height', 0)}px < {PoseTrustConfig.min_reliable_side}px); "
                "compression/downscale artefacts reduce face-swap & AI-generation reliability (NT-2)."
            )
        if blurry_ratio >= 0.6:
            degraded_reasons.append(
                f"Severe blur/softness detected (mean Laplacian sharpness {mean_sharpness} < {PoseTrustConfig.min_sharpness_laplacian})."
            )
        if is_video and not audio_result.get("available") and low_res_ratio >= 0.5:
            degraded_reasons.append("No usable speech track to cross-check visual findings.")

        degraded_mode = len(degraded_reasons) > 0

        quality_metrics = {
            "frames_checked_for_quality": len(sharpness_values),
            "mean_sharpness": mean_sharpness,
            "low_res_frames": low_res_frames,
            "blurry_frames": blurry_frames,
            "multi_face_frames": multi_face_frames,
            "no_face_frames": no_face_frames,
            "face_coverage_pct": round(((processed_count - no_face_frames) / max(processed_count, 1)) * 100.0, 1),
            "degraded_mode": degraded_mode,
            "degraded_reasons": degraded_reasons,
        }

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
            effnet_score=effnet_score,
            vit_fft_score=vit_fft_score,
            degraded_mode=degraded_mode,
            degraded_reasons=degraded_reasons,
            disagreement_gap=PoseTrustConfig.uncertainty_disagreement_gap,
        )

        elapsed = round(time.time() - start_time, 2)
        fake_frame_count = sum(1 for s in frame_scores if s >= 0.5)
        suspicious_intervals = self._compute_suspicious_intervals(frame_scores, frame_timestamps, 0.5)

        emit_event(
            "analysis_degraded" if fusion_out["degraded"] else "analysis_completed",
            severity="warning" if fusion_out["degraded"] else "info",
            payload={
                "evidence_id": evidence_id,
                "media_type": "video" if is_video else "image",
                "outcome": fusion_out["outcome"],
                "overall_score": fusion_out["overall_fake_probability"],
                "frames_analyzed": processed_count,
                "elapsed_s": elapsed,
                "degraded": fusion_out["degraded"],
                "degraded_reasons": fusion_out["degraded_reasons"],
                "uncertainty_flags": fusion_out["uncertainty_flags"],
            },
        )

        return {
            "evidence_id": evidence_id,
            "media_type": "video" if is_video else "image",
            "video_metadata": video_meta,
            "outcome": fusion_out["outcome"],
            "overall_fake_probability": fusion_out["overall_fake_probability"],
            "peak_fake_probability": round(peak_visual, 4),
            "confidence": fusion_out["confidence"],
            "degraded_mode": fusion_out["degraded"],
            "degraded_reasons": fusion_out["degraded_reasons"],
            "uncertainty_flags": fusion_out["uncertainty_flags"],
            "modality_weights": fusion_out["modality_weights"],
            "modality_scores": {
                "visual": visual_score,
                "effnet_faceswap": effnet_score,
                "ai_diffusion": ai_gen_score,
                "vit_fft_fusion": vit_fft_score,
                "spectral": spectral_score,
                "pose": pose_result.get("pose_anomaly_score"),
                "audio": audio_result.get("audio_anomaly_score"),
            },
            "quality_metrics": quality_metrics,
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
                "trained_fusion_loaded": self.vit_fft_clf is not None,
                "artifacts": fft_artifacts,
                "summary": fft_summaries[0] if fft_summaries else None,
            },
            "pose_analysis": pose_result,
            "audio_analysis": audio_result,
            "metadata_info": metadata_info,
            "analysis_time_seconds": elapsed,
            "integrity_status": self.integrity,
            "models_used": {
                "visual_classifier": "EfficientNet-B0 (Face-Swap)",
                "ai_diffusion": "buildborderless/CommunityForensics-DeepfakeDet-ViT" if ai_gen_score is not None else "Skipped (<192px) / Disabled",
                "vit_fft_classifier": "Trained 1,080-d LogisticRegression" if self.vit_fft_clf is not None else "Not Loaded (FFT heuristic active)",
                "face_detector": get_active_face_detector_name(),
                "spectral": "2D FFT (128x128 Hann, 312-dim)" if enable_fft else "Disabled",
                "spatial_features": "ViT-B/16 (768-dim)" if vit_dim else "Disabled",
                "pose": pose_result.get("backend", "Disabled"),
                "audio": audio_result.get("audio_model", "Disabled") if audio_result.get("available") else "Unavailable / N/A",
                "explainability": "Grad-CAM 3-Panel (Class 1: Manipulation)" if enable_gradcam else "Disabled",
            },
        }
