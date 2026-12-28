"""
PoseTrust — Multimodal Fusion & Safe Degraded-Mode Investigation Engine
Combines Visual (EfficientNet-B0 + CommunityForensics AI-Gen + optional ViT+FFT),
Spectral (2D FFT), Pose (RTMW 133-kp / Temporal), and Audio (Wav2Vec2 + Lip-Voice Sync).
Enforces CYBER-05 NT-1 (poor generalisation/disagreement) and NT-2 (compression/low-res)
fail-secure guardrails so degraded inputs never emit misleading high-confidence 'Real' verdicts.
"""

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

FUSION_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "multimodal_fusion.joblib"
_FUSION_MODEL_CACHE = None


def _try_load_fusion_model():
    global _FUSION_MODEL_CACHE
    if _FUSION_MODEL_CACHE is not None:
        return _FUSION_MODEL_CACHE
    if not FUSION_MODEL_PATH.exists():
        return None
    try:
        import joblib
        bundle = joblib.load(str(FUSION_MODEL_PATH))
        model = bundle.get("model") if isinstance(bundle, dict) else None
        # Forward-compat shim: scikit-learn 1.6.x pickled SimpleImputer uses _fill_dtype,
        # renamed to _fit_dtype in scikit-learn >=1.7 (keeps pinned .joblib SHA-256 untouched).
        if model is not None and hasattr(model, "calibrated_classifiers_"):
            for cc in model.calibrated_classifiers_:
                est = getattr(cc, "estimator", None)
                if est is not None and hasattr(est, "named_steps"):
                    imp = est.named_steps.get("imputer")
                    if imp is not None and not hasattr(imp, "_fill_dtype"):
                        imp._fill_dtype = getattr(imp, "_fit_dtype", np.float32)
        _FUSION_MODEL_CACHE = bundle
        return _FUSION_MODEL_CACHE
    except Exception:
        return None


def fuse_modalities(
    faces_detected: int,
    visual_score: Optional[float],
    spectral_score: Optional[float],
    pose_score: Optional[float],
    audio_score: Optional[float],
    ai_gen_score: Optional[float] = None,
    voice_fake_score: Optional[float] = None,
    lip_sync_score: Optional[float] = None,
    effnet_score: Optional[float] = None,
    vit_fft_score: Optional[float] = None,
    degraded_mode: bool = False,
    degraded_reasons: Optional[List[str]] = None,
    disagreement_gap: float = 0.55,
) -> Dict[str, object]:
    """Fuse active modality scores with explicit degraded-mode & uncertainty guardrails."""
    reasons: List[str] = list(degraded_reasons or [])

    if (
        faces_detected == 0
        and visual_score is None
        and ai_gen_score is None
        and pose_score is None
        and audio_score is None
    ):
        return {
            "overall_fake_probability": 0.0,
            "confidence": 0.0,
            "outcome": "Insufficient Evidence",
            "degraded": True,
            "degraded_reasons": reasons or ["No analyzable faces, pose, or speech detected."],
            "uncertainty_flags": ["no_signal"],
            "modality_weights": {},
        }

    candidates = [
        ("visual", visual_score, 0.48),
        ("vit_fft", vit_fft_score, 0.14),
        ("spectral", spectral_score, 0.03),
        ("pose", pose_score, 0.15),
        ("audio", audio_score, 0.20),
    ]

    active = [(name, score, w) for name, score, w in candidates if score is not None]
    if not active:
        return {
            "overall_fake_probability": 0.0,
            "confidence": 0.0,
            "outcome": "Insufficient Evidence",
            "degraded": True,
            "degraded_reasons": reasons or ["No modality scores available."],
            "uncertainty_flags": ["no_active_modalities"],
            "modality_weights": {},
        }

    total_w = sum(w for _, _, w in active)
    fused = sum(score * (w / total_w) for _, score, w in active)
    fusion_mode = "weighted_heuristic"

    # Trained calibrated meta-classifier (multimodal_fusion.joblib) applies when
    # core multimodal video streams (pose + audio) are present; otherwise its
    # SimpleImputer(fill_value=0.0) falsely treats missing modalities as 0.0 (Real).
    trained = _try_load_fusion_model()
    if trained is not None and pose_score is not None and audio_score is not None:
        try:
            feats_map = {
                "effnet_faceswap": effnet_score,
                "ai_diffusion": ai_gen_score,
                "vit_fft_fusion": vit_fft_score,
                "spectral": spectral_score,
                "pose": pose_score,
                "audio": audio_score,
                "lip_sync": lip_sync_score,
            }
            vec = np.array([[np.nan if feats_map.get(k) is None else float(feats_map[k]) for k in trained["features"]]], dtype=np.float32)
            fused = float(trained["model"].predict_proba(vec)[0, 1])
            fusion_mode = "trained_calibrated_lr"
        except Exception:
            fusion_mode = "weighted_heuristic"

    # Strong single-stream forensic triggers (avoid diluting clear manipulation signals).
    # Note: vit_fft_fusion (AUC 0.79) contributes via weighted fusion rather than a hard veto
    # so out-of-domain portraits do not override strong real verdicts from EffNet/AI-Gen.
    if visual_score is not None and visual_score >= 0.60:
        fused = max(fused, 0.80 * visual_score + 0.20 * fused)
    if ai_gen_score is not None and ai_gen_score >= 0.60:
        fused = max(fused, 0.82 * ai_gen_score + 0.18 * fused)
    if voice_fake_score is not None and voice_fake_score >= 0.70:
        fused = max(fused, 0.75 * voice_fake_score + 0.25 * fused)
    # Note: lip_sync contributes via the audio stream & trained multimodal meta-classifier
    # rather than a hard single-stream veto (avoids false positives on minor A/V codec lag).

    fused = round(float(max(0.0, min(1.0, fused))), 4)

    # NT-1 cross-stream disagreement detection
    uncertainty_flags: List[str] = []
    if effnet_score is not None and ai_gen_score is not None:
        if abs(effnet_score - ai_gen_score) >= disagreement_gap:
            uncertainty_flags.append("effnet_vs_aigen_disagreement")
    if visual_score is not None and audio_score is not None:
        if abs(visual_score - audio_score) >= disagreement_gap:
            uncertainty_flags.append("visual_vs_audio_disagreement")

    # Decide outcome with NT-2 fail-secure degraded mode
    if fused >= 0.50:
        outcome = "Potential Manipulation"
        confidence = round(fused, 4)
        if degraded_mode:
            # Cap confidence explicitly when input quality is degraded
            confidence = round(min(confidence, 0.75), 4)
    elif degraded_mode:
        outcome = "Inconclusive / Degraded Quality"
        # Do NOT report misleading 90%+ confidence on low-res/blurry/tampered media
        confidence = round(min(1.0 - fused, 0.45), 4)
    else:
        outcome = "No Strong Indication"
        confidence = round(1.0 - fused, 4)

    return {
        "overall_fake_probability": fused,
        "confidence": confidence,
        "outcome": outcome,
        "degraded": bool(degraded_mode),
        "degraded_reasons": reasons,
        "uncertainty_flags": uncertainty_flags,
        "fusion_mode": fusion_mode,
        "modality_weights": {name: round(w / total_w, 3) for name, _, w in active},
    }
