"""
PoseTrust — AI-Generated / Diffusion Media Detector
Uses umm-maybe/AI-image-detector (benchmarked against real phone & Gemini photos)
evaluating both full frame and detected face crop for high separation.
"""

from typing import Optional
import numpy as np
from PIL import Image

_ai_pipe = None
_MODEL_ID = "umm-maybe/AI-image-detector"


def _get_pipeline():
    global _ai_pipe
    if _ai_pipe is not None:
        return _ai_pipe
    from transformers import pipeline

    _ai_pipe = pipeline("image-classification", model=_MODEL_ID, device=-1)
    return _ai_pipe


def _score_pil(pil_img: Image.Image) -> Optional[float]:
    clf = _get_pipeline()
    preds = clf(pil_img)
    for p in preds:
        lbl = str(p.get("label", "")).lower()
        if "artificial" in lbl or "ai" in lbl or "fake" in lbl:
            return float(p["score"])
    for p in preds:
        lbl = str(p.get("label", "")).lower()
        if "human" in lbl or "real" in lbl:
            return float(1.0 - p["score"])
    return None


def predict_ai_generated_rgb(
    img_rgb: np.ndarray,
    face_rgb: Optional[np.ndarray] = None,
) -> Optional[float]:
    """
    Predict probability [0.0 .. 1.0] that an image/frame is AI-generated.
    Weights face-crop score higher when available so plain studio backgrounds
    don't dilute or bias the detector.
    """
    try:
        full_score = _score_pil(Image.fromarray(img_rgb))
        if full_score is None:
            return None
        if face_rgb is not None and face_rgb.size > 0:
            face_score = _score_pil(Image.fromarray(face_rgb))
            if face_score is not None:
                return round(0.35 * full_score + 0.65 * face_score, 4)
        return round(full_score, 4)
    except Exception as e:
        print(f"[PoseTrust] AI-image diffusion check skipped: {e}")
        return None
