"""
PoseTrust — Whole-Body Pose & Temporal Motion Dynamics Analyzer
Supports:
  1. RTMLib / RTMW 133-keypoint whole-body estimation (17 body, 6 foot, 68 face, 42 hands)
  2. MediaPipe Pose (33-keypoint) fallback
Analyzes temporal consistency across frames:
  - Joint jitter index (high-frequency frame-to-frame acceleration spikes)
  - Frozen limb detection (abnormally low variance in shoulders/arms)
  - Head-shoulder posture correlation & head yaw/pitch stability
  - Anatomical keypoint coverage (at confidence threshold 0.4 per report Table 7.6)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import cv2
import numpy as np

CONF_THRESHOLD = 0.4
POSE_GRU_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_temporal_gru.pth"

# Standard 17 COCO body skeleton edges for Canvas rendering
BODY_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

# MediaPipe 33-point to COCO-17 mapping
MP_TO_COCO17 = [
    0, 2, 5, 7, 8,        # nose, eyes, ears
    11, 12, 13, 14, 15, 16,  # shoulders, elbows, wrists
    23, 24, 25, 26, 27, 28,  # hips, knees, ankles
]


class WholeBodyPoseAnalyzer:
    def __init__(self) -> None:
        self.backend_name = "none"
        self.wholebody = None
        self.mp_pose = None
        self.temporal_gru = None
        self._init_backend()
        self._init_temporal_gru()

    def _init_temporal_gru(self) -> None:
        """Optionally load trained TemporalPoseBiGRU weights when placed in backend/models/."""
        if not POSE_GRU_PATH.exists():
            return
        try:
            import torch
            import torch.nn as nn

            class _BiGRU(nn.Module):
                def __init__(self, input_dim: int = 68, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.25):
                    super().__init__()
                    self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=dropout)
                    self.head = nn.Sequential(nn.Linear(hidden_dim * 2, 64), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(64, 1))

                def forward(self, x):
                    out, _ = self.gru(x)
                    return self.head(out.mean(dim=1))

            ckpt = torch.load(str(POSE_GRU_PATH), map_location="cpu", weights_only=False)
            m = _BiGRU(input_dim=int(ckpt.get("input_dim", 68)))
            m.load_state_dict(ckpt["model_state_dict"])
            m.eval()
            self.temporal_gru = (m, int(ckpt.get("max_len", 60)))
        except Exception:
            self.temporal_gru = None

    def _score_temporal_gru(
        self, valid_coords: List[np.ndarray], valid_masks: Optional[List[np.ndarray]] = None
    ) -> Optional[float]:
        if self.temporal_gru is None or len(valid_coords) < 3:
            return None
        try:
            import torch
            model, max_len = self.temporal_gru
            arr = np.stack(valid_coords, axis=0)
            # Require visible shoulders in >=50% of frames; tight face-only crops collapse
            # shoulder-width scaling and produce spurious 0.9999 out-of-distribution scores.
            if valid_masks is not None and len(valid_masks) == len(valid_coords):
                m_arr = np.stack(valid_masks, axis=0)
                both_sh = m_arr[:, 5] & m_arr[:, 6]
                if float(np.mean(both_sh)) < 0.50:
                    return None
            sh_mid = (arr[:, 5:6, :] + arr[:, 6:7, :]) / 2.0
            sh_w = np.linalg.norm(arr[:, 5, :] - arr[:, 6, :], axis=-1)
            scale = float(max(np.median(sh_w), 0.10))
            norm_xy = (arr - sh_mid) / scale
            vel_xy = np.diff(norm_xy, axis=0, prepend=norm_xy[:1])
            feats = np.concatenate([norm_xy, vel_xy], axis=-1).reshape(len(norm_xy), 68)
            if len(feats) >= max_len:
                feats = feats[np.linspace(0, len(feats) - 1, max_len, dtype=int)]
            else:
                padded = np.zeros((max_len, 68), dtype=np.float32)
                padded[: len(feats)] = feats
                feats = padded
            with torch.no_grad():
                prob = float(torch.sigmoid(model(torch.from_numpy(feats).unsqueeze(0))).item())
            return round(prob, 4)
        except Exception:
            return None

    def _init_backend(self) -> None:
        # 1. Try RTMLib Wholebody Lightweight (133 keypoints, >3x faster on CPU)
        try:
            from rtmlib import Wholebody

            self.wholebody = Wholebody(
                to_openpose=False,
                mode="lightweight",
                backend="onnxruntime",
                device="cpu",
            )
            self.backend_name = "RTMW / RTMLib Lightweight (133-Keypoint)"
            return
        except Exception:
            pass

        # 2. Fallback to MediaPipe Pose (from Abstract)
        try:
            import mediapipe as mp

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
                self.mp_pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    min_detection_confidence=0.4,
                    min_tracking_confidence=0.4,
                )
                self.backend_name = "MediaPipe Pose (33-Keypoint)"
                return
        except Exception:
            pass

    def _extract_frame_pose(self, frame_bgr: np.ndarray) -> Optional[Dict[str, Any]]:
        h, w = frame_bgr.shape[:2]

        if self.wholebody is not None:
            kpts, scores = self.wholebody(frame_bgr)
            if kpts is None or len(kpts) == 0:
                return None
            # Take primary person (first detection)
            kp = kpts[0]     # (133, 2)
            sc = scores[0]   # (133,)
            body_kp = kp[:17]
            body_sc = sc[:17]

            coverage = {
                "body": {"expected": 17, "detected": int(np.sum(sc[0:17] >= CONF_THRESHOLD))},
                "feet": {"expected": 6, "detected": int(np.sum(sc[17:23] >= CONF_THRESHOLD))},
                "face": {"expected": 68, "detected": int(np.sum(sc[23:91] >= CONF_THRESHOLD))},
                "left_hand": {"expected": 21, "detected": int(np.sum(sc[91:112] >= CONF_THRESHOLD))},
                "right_hand": {"expected": 21, "detected": int(np.sum(sc[112:133] >= CONF_THRESHOLD))},
                "total_expected": 133,
                "total_detected": int(np.sum(sc >= CONF_THRESHOLD)),
            }
            # Extract Mouth Aspect Ratio (MAR) from RTMW 68-face landmarks (indices 23..90)
            # Outer lip corners: 48 (71), 54 (77); inner vertical: 62 (85), 66 (89); outer vertical: 51 (74), 57 (80)
            mouth_mar = None
            if len(kp) >= 91:
                lip_sc = [sc[71], sc[77], sc[74], sc[80], sc[85], sc[89]]
                if min(lip_sc) >= CONF_THRESHOLD:
                    w_lip = float(np.linalg.norm(kp[71] - kp[77])) + 1e-6
                    h_inner = float(np.linalg.norm(kp[85] - kp[89]))
                    h_outer = float(np.linalg.norm(kp[74] - kp[80]))
                    mouth_mar = round((0.6 * h_inner + 0.4 * h_outer) / w_lip, 4)

            return {
                "keypoints_norm": [
                    [round(float(body_kp[i, 0] / max(w, 1)), 4), round(float(body_kp[i, 1] / max(h, 1)), 4), round(float(body_sc[i]), 3)]
                    for i in range(17)
                ],
                "coverage": coverage,
                "mouth_mar": mouth_mar,
            }

        if self.mp_pose is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = self.mp_pose.process(rgb)
            if not res.pose_landmarks:
                return None
            lms = res.pose_landmarks.landmark
            kp_norm = []
            body_detected = 0
            for idx in MP_TO_COCO17:
                lm = lms[idx]
                vis = float(lm.visibility)
                if vis >= CONF_THRESHOLD:
                    body_detected += 1
                kp_norm.append([round(float(lm.x), 4), round(float(lm.y), 4), round(vis, 3)])

            coverage = {
                "body": {"expected": 17, "detected": body_detected},
                "feet": {"expected": 6, "detected": int(sum(1 for i in [29, 30, 31, 32] if lms[i].visibility >= CONF_THRESHOLD))},
                "face": {"expected": 11, "detected": int(sum(1 for i in range(0, 11) if lms[i].visibility >= CONF_THRESHOLD))},
                "left_hand": {"expected": 3, "detected": int(sum(1 for i in [17, 19, 21] if lms[i].visibility >= CONF_THRESHOLD))},
                "right_hand": {"expected": 3, "detected": int(sum(1 for i in [18, 20, 22] if lms[i].visibility >= CONF_THRESHOLD))},
                "total_expected": 33,
                "total_detected": int(sum(1 for lm in lms if lm.visibility >= CONF_THRESHOLD)),
            }
            return {"keypoints_norm": kp_norm, "coverage": coverage}

        return None

    def extract_frame_pose(self, frame_bgr: np.ndarray) -> Optional[Dict[str, Any]]:
        """Public wrapper for streaming single-frame pose extraction."""
        if self.backend_name == "none":
            return None
        return self._extract_frame_pose(frame_bgr)

    def summarize_sequence(self, extracted_poses: List[Optional[Dict[str, Any]]]) -> Dict[str, Any]:
        """Compute temporal pose dynamics from a streamed sequence of extracted pose dicts."""
        if self.backend_name == "none":
            return {
                "available": False,
                "backend": "Unavailable",
                "pose_anomaly_score": None,
                "coverage": None,
                "dynamics": {},
                "skeleton_frames": [],
                "edges": BODY_EDGES,
            }

        skeleton_frames = []
        coverages = []
        valid_coords = []
        valid_masks = []

        for idx, pose in enumerate(extracted_poses):
            if pose is None:
                continue
            f_num = int(pose.get("frame_idx", idx + 1))
            skeleton_frames.append({
                "frame_idx": f_num,
                "detected": True,
                "keypoints": pose["keypoints_norm"],
            })
            coverages.append(pose["coverage"])
            valid_coords.append(np.array([[p[0], p[1]] for p in pose["keypoints_norm"]], dtype=np.float32))
            valid_masks.append(np.array([p[2] >= CONF_THRESHOLD for p in pose["keypoints_norm"]], dtype=bool))

        # Keep up to 120 evenly-spaced skeleton frames for UI Canvas animation
        if len(skeleton_frames) > 120:
            idxs = np.linspace(0, len(skeleton_frames) - 1, 120, dtype=int)
            skeleton_frames = [skeleton_frames[i] for i in idxs]

        if not coverages:
            return {
                "available": False,
                "backend": self.backend_name,
                "pose_anomaly_score": None,
                "coverage": None,
                "dynamics": {"note": "No full/upper body landmarks detected above threshold 0.4"},
                "skeleton_frames": skeleton_frames,
                "edges": BODY_EDGES,
            }

        last_cov = coverages[-1]
        total_pct = round(
            float(np.mean([c["total_detected"] / max(c["total_expected"], 1) for c in coverages])) * 100, 1
        )
        coverage_summary = {
            **last_cov,
            "coverage_percent": total_pct,
        }

        dynamics: Dict[str, Any] = {
            "frames_with_pose": len(valid_coords),
            "jitter_index": 0.0,
            "frozen_limb_score": 0.0,
            "head_shoulder_sync": 1.0,
            "flagged_joints": [],
        }

        if len(valid_coords) >= 3:
            seq = np.stack(valid_coords, axis=0)      # (T, 17, 2)
            mask = np.stack(valid_masks, axis=0)      # (T, 17)

            # Anchor by visible shoulder midpoint/width, or visible head center when tight-cropped
            both_sh = mask[:, 5] & mask[:, 6]
            if np.any(both_sh):
                anchor = np.where(
                    both_sh[:, None, None],
                    (seq[:, 5:6, :] + seq[:, 6:7, :]) / 2.0,
                    np.mean(seq[:, 0:5, :], axis=1, keepdims=True),
                )
                sh_w = np.linalg.norm(seq[both_sh, 5, :] - seq[both_sh, 6, :], axis=-1)
                scale = float(max(np.median(sh_w), 0.10))
            else:
                anchor = np.mean(seq[:, 0:5, :], axis=1, keepdims=True)
                ear_w = np.linalg.norm(seq[:, 3, :] - seq[:, 4, :], axis=-1)
                scale = float(max(np.median(ear_w) * 2.2, 0.20))

            norm_seq = (seq - anchor) / scale
            vel = np.diff(norm_seq, axis=0)
            vel_valid = mask[1:] & mask[:-1]
            vel_mag = np.where(vel_valid, np.linalg.norm(vel, axis=-1), np.nan)

            accel = np.diff(vel, axis=0)
            accel_valid = mask[2:] & mask[1:-1] & mask[:-2]
            accel_mag = np.where(accel_valid, np.linalg.norm(accel, axis=-1), np.nan)

            jitter_per_joint = np.array([
                float(np.nanmean(accel_mag[:, j])) if np.any(~np.isnan(accel_mag[:, j])) else 0.0
                for j in range(17)
            ])
            visible_joints = [j for j in range(17) if np.sum(accel_valid[:, j]) >= 2]
            jitter_index = float(np.mean(jitter_per_joint[visible_joints])) if visible_joints else 0.0

            head_vel_vals = vel_mag[:, 0:5]
            limb_vel_vals = vel_mag[:, 5:11]
            head_motion = float(np.nanmean(head_vel_vals)) if np.any(~np.isnan(head_vel_vals)) else 0.0
            # Only evaluate frozen upper-body limbs when upper-body keypoints are actually in frame
            limb_visible_count = int(np.sum(~np.isnan(limb_vel_vals)))
            if limb_visible_count >= 6:
                limb_motion = float(np.nanmean(limb_vel_vals))
                frozen_score = float(np.clip((head_motion - limb_motion) / (head_motion + 0.02), 0.0, 1.0))
            else:
                frozen_score = 0.0

            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                head_v = np.nanmean(vel_mag[:, 0:3], axis=1) if np.any(~np.isnan(vel_mag[:, 0:3])) else np.array([])
                sh_v = np.nanmean(vel_mag[:, 5:7], axis=1) if np.any(~np.isnan(vel_mag[:, 5:7])) else np.array([])
            if len(head_v) >= 3 and len(sh_v) >= 3:
                both_hs = ~np.isnan(head_v) & ~np.isnan(sh_v)
                if np.sum(both_hs) >= 3 and np.std(head_v[both_hs]) > 1e-5 and np.std(sh_v[both_hs]) > 1e-5:
                    corr = float(np.corrcoef(head_v[both_hs], sh_v[both_hs])[0, 1])
                    head_shoulder_sync = float(np.clip((corr + 1.0) / 2.0, 0.0, 1.0))
                else:
                    head_shoulder_sync = 0.75
            else:
                head_shoulder_sync = 0.75

            joint_names = [
                "Nose", "L-Eye", "R-Eye", "L-Ear", "R-Ear",
                "L-Shoulder", "R-Shoulder", "L-Elbow", "R-Elbow",
                "L-Wrist", "R-Wrist", "L-Hip", "R-Hip",
                "L-Knee", "R-Knee", "L-Ankle", "R-Ankle",
            ]
            flagged = [
                joint_names[i]
                for i in visible_joints
                if jitter_per_joint[i] > jitter_index * 1.6 and jitter_per_joint[i] > 0.04
            ]

            gru_score = self._score_temporal_gru(valid_coords, valid_masks)
            if gru_score is not None:
                pose_anomaly = gru_score
                dynamics_model = "TemporalPoseBiGRU (Trained)"
            elif not np.any(both_sh):
                # Face-only clip without visible upper body: do not emit a fabricated body-pose score
                pose_anomaly = None
                dynamics_model = "Skipped (No Visible Shoulders)"
            else:
                pose_anomaly = float(
                    np.clip(
                        0.45 * min(jitter_index * 3.0, 1.0)
                        + 0.35 * frozen_score
                        + 0.20 * (1.0 - head_shoulder_sync),
                        0.05,
                        0.95,
                    )
                )
                dynamics_model = "Confidence-Masked Trajectory Heuristic"

            dynamics = {
                "frames_with_pose": len(valid_coords),
                "jitter_index": round(jitter_index, 4),
                "frozen_limb_score": round(frozen_score, 4),
                "head_shoulder_sync": round(head_shoulder_sync, 4),
                "flagged_joints": flagged,
                "scoring_mode": dynamics_model,
            }
        else:
            # Static image or <3 frames: landmark extraction only (no temporal dynamics to score)
            pose_anomaly = None

        return {
            "available": True,
            "backend": self.backend_name,
            "pose_anomaly_score": round(pose_anomaly, 4) if pose_anomaly is not None else None,
            "coverage": coverage_summary,
            "dynamics": dynamics,
            "skeleton_frames": skeleton_frames,
            "edges": BODY_EDGES,
        }

    def render_pose_panels(
        self, frame_bgr: np.ndarray, pose: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, np.ndarray]]:
        """Render 3 forensic pose panels: original, skeleton overlay on frame, and skeleton-only."""
        if frame_bgr is None or pose is None or not pose.get("keypoints_norm"):
            return None
        orig_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = orig_rgb.shape[:2]
        # Ensure readable panel resolution even on tight low-res clips
        scale = max(1, int(round(360 / max(min(h, w), 1))))
        if scale > 1 and max(h, w) * scale <= 960:
            disp_rgb = cv2.resize(orig_rgb, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        else:
            disp_rgb = orig_rgb.copy()
        dh, dw = disp_rgb.shape[:2]

        overlay_rgb = disp_rgb.copy()
        skeleton_rgb = np.full((dh, dw, 3), (7, 9, 15), dtype=np.uint8)
        kps = pose["keypoints_norm"]
        line_t = max(2, min(4, dw // 180))
        pt_r = max(3, min(6, dw // 120))

        for a, b in BODY_EDGES:
            if a < len(kps) and b < len(kps) and kps[a][2] > 0.25 and kps[b][2] > 0.25:
                p1 = (int(kps[a][0] * dw), int(kps[a][1] * dh))
                p2 = (int(kps[b][0] * dw), int(kps[b][1] * dh))
                cv2.line(overlay_rgb, p1, p2, (6, 182, 212), line_t, cv2.LINE_AA)
                cv2.line(skeleton_rgb, p1, p2, (6, 182, 212), line_t, cv2.LINE_AA)

        for x_n, y_n, conf in kps:
            if conf > 0.25:
                pt = (int(x_n * dw), int(y_n * dh))
                color = (99, 102, 241) if conf >= CONF_THRESHOLD else (245, 158, 11)
                cv2.circle(overlay_rgb, pt, pt_r, color, -1, cv2.LINE_AA)
                cv2.circle(skeleton_rgb, pt, pt_r, color, -1, cv2.LINE_AA)

        return {
            "original": disp_rgb,
            "overlay": overlay_rgb,
            "skeleton": skeleton_rgb,
        }

    def analyze_frames(self, frames_bgr: List[np.ndarray]) -> Dict[str, Any]:
        """Extract poses across an in-memory list of frames and compute temporal dynamics."""
        if not frames_bgr or self.backend_name == "none":
            return self.summarize_sequence([])
        extracted = [self._extract_frame_pose(f) for f in frames_bgr]
        return self.summarize_sequence(extracted)
