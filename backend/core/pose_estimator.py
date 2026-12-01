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

from typing import Any, Dict, List, Optional
import cv2
import numpy as np

CONF_THRESHOLD = 0.4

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
        self._init_backend()

    def _init_backend(self) -> None:
        # 1. Try RTMLib Wholebody (133 keypoints) as specified in the report
        try:
            from rtmlib import Wholebody

            self.wholebody = Wholebody(
                to_openpose=False,
                mode="balanced",
                backend="onnxruntime",
                device="cpu",
            )
            self.backend_name = "RTMW / RTMLib (133-Keypoint)"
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

        for idx, pose in enumerate(extracted_poses):
            if pose is None:
                skeleton_frames.append({"frame_idx": idx + 1, "detected": False, "keypoints": []})
                continue
            skeleton_frames.append({
                "frame_idx": idx + 1,
                "detected": True,
                "keypoints": pose["keypoints_norm"],
            })
            coverages.append(pose["coverage"])
            valid_coords.append(np.array([[p[0], p[1]] for p in pose["keypoints_norm"]], dtype=np.float32))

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
            seq = np.stack(valid_coords, axis=0)
            shoulder_mid = (seq[:, 5:6, :] + seq[:, 6:7, :]) / 2.0
            shoulder_w = np.linalg.norm(seq[:, 5, :] - seq[:, 6, :], axis=-1, keepdims=True)
            scale = np.maximum(np.median(shoulder_w), 0.05)
            norm_seq = (seq - shoulder_mid) / scale

            vel = np.diff(norm_seq, axis=0)
            accel = np.diff(vel, axis=0)
            accel_mag = np.linalg.norm(accel, axis=-1)
            vel_mag = np.linalg.norm(vel, axis=-1)

            jitter_per_joint = np.mean(accel_mag, axis=0)
            jitter_index = float(np.mean(jitter_per_joint))

            head_motion = float(np.mean(vel_mag[:, 0:5]))
            limb_motion = float(np.mean(vel_mag[:, 5:11]))
            frozen_score = float(np.clip((head_motion - limb_motion) / (head_motion + 0.02), 0.0, 1.0))

            head_v = np.mean(vel_mag[:, 0:3], axis=1)
            sh_v = np.mean(vel_mag[:, 5:7], axis=1)
            if np.std(head_v) > 1e-5 and np.std(sh_v) > 1e-5:
                corr = float(np.corrcoef(head_v, sh_v)[0, 1])
                head_shoulder_sync = float(np.clip((corr + 1.0) / 2.0, 0.0, 1.0))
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
                for i in range(17)
                if jitter_per_joint[i] > jitter_index * 1.6 and jitter_per_joint[i] > 0.04
            ]

            pose_anomaly = float(
                np.clip(
                    0.45 * min(jitter_index * 3.0, 1.0)
                    + 0.35 * frozen_score
                    + 0.20 * (1.0 - head_shoulder_sync),
                    0.05,
                    0.95,
                )
            )

            dynamics = {
                "frames_with_pose": len(valid_coords),
                "jitter_index": round(jitter_index, 4),
                "frozen_limb_score": round(frozen_score, 4),
                "head_shoulder_sync": round(head_shoulder_sync, 4),
                "flagged_joints": flagged,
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

    def analyze_frames(self, frames_bgr: List[np.ndarray]) -> Dict[str, Any]:
        """Extract poses across an in-memory list of frames and compute temporal dynamics."""
        if not frames_bgr or self.backend_name == "none":
            return self.summarize_sequence([])
        extracted = [self._extract_frame_pose(f) for f in frames_bgr]
        return self.summarize_sequence(extracted)
