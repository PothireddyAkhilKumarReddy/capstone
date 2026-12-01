"""
PoseTrust — Multimodal Fusion & Investigation Outcome Engine
Combines Visual (EfficientNet-B0 + AI-Diffusion), Spectral (2D FFT),
Pose (RTMW 133-kp / Temporal), and Audio (Wav2Vec2 Voice + Lip-Voice Sync) streams.
"""

from typing import Dict, Optional


def fuse_modalities(
    faces_detected: int,
    visual_score: Optional[float],
    spectral_score: Optional[float],
    pose_score: Optional[float],
    audio_score: Optional[float],
    ai_gen_score: Optional[float] = None,
    voice_fake_score: Optional[float] = None,
    lip_sync_score: Optional[float] = None,
) -> Dict[str, object]:
    """Fuse available modality scores (handles images and videos gracefully)."""
    if faces_detected == 0 and visual_score is None and ai_gen_score is None and pose_score is None and audio_score is None:
        return {
            "overall_fake_probability": 0.0,
            "confidence": 0.0,
            "outcome": "Insufficient Evidence",
            "modality_weights": {},
        }

    candidates = [
        ("visual", visual_score, 0.50),
        ("spectral", spectral_score, 0.12),
        ("pose", pose_score, 0.16),
        ("audio", audio_score, 0.22),
    ]

    active = [(name, score, w) for name, score, w in candidates if score is not None]
    if not active:
        return {
            "overall_fake_probability": 0.0,
            "confidence": 0.0,
            "outcome": "Insufficient Evidence",
            "modality_weights": {},
        }

    total_w = sum(w for _, _, w in active)
    fused = sum(score * (w / total_w) for _, score, w in active)

    # Strong single-stream forensic triggers:
    # 1. Visual face-swap / AI diffusion clearly flagged
    if visual_score is not None and visual_score >= 0.60:
        fused = max(fused, 0.80 * visual_score + 0.20 * fused)
    if ai_gen_score is not None and ai_gen_score >= 0.60:
        fused = max(fused, 0.82 * ai_gen_score + 0.18 * fused)
    # 2. Cloned / AI-synthesized speech clearly flagged by Wav2Vec2
    if voice_fake_score is not None and voice_fake_score >= 0.70:
        fused = max(fused, 0.75 * voice_fake_score + 0.25 * fused)
    # 3. Severe lip-voice desync across video frames
    if lip_sync_score is not None and lip_sync_score <= 0.30:
        desync = 1.0 - lip_sync_score
        fused = max(fused, 0.65 * desync + 0.35 * fused)

    fused = round(float(max(0.0, min(1.0, fused))), 4)

    if fused >= 0.5:
        outcome = "Potential Manipulation"
        confidence = round(fused, 4)
    else:
        outcome = "No Strong Indication"
        confidence = round(1.0 - fused, 4)

    return {
        "overall_fake_probability": fused,
        "confidence": confidence,
        "outcome": outcome,
        "modality_weights": {name: round(w / total_w, 3) for name, _, w in active},
    }
