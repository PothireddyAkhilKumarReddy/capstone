"""
PoseTrust — AI-Generated / Diffusion Media Detector
Uses buildborderless/CommunityForensics-DeepfakeDet-ViT (CVPR 2025, trained across 4,803 generators)
on unmodified full-resolution frames/images (>= 192px) to separate Gemini/Midjourney portraits
from real phone photos with minimal false positives.
"""

from typing import Optional
import numpy as np
from PIL import Image
import torch

_cf_processor = None
_cf_model = None
_MODEL_ID = "buildborderless/CommunityForensics-DeepfakeDet-ViT"


def _get_model():
    global _cf_processor, _cf_model
    if _cf_model is not None and _cf_processor is not None:
        return _cf_processor, _cf_model
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    _cf_processor = AutoImageProcessor.from_pretrained(_MODEL_ID)
    _cf_model = AutoModelForImageClassification.from_pretrained(_MODEL_ID)
    _cf_model.eval()
    return _cf_processor, _cf_model


def predict_ai_generated_rgb(
    img_rgb: np.ndarray,
    face_rgb: Optional[np.ndarray] = None,
) -> Optional[float]:
    """
    Predict probability [0.0 .. 1.0] that an image/frame is AI-generated.
    Evaluates ONLY the unmodified full frame (>= 192px min side) because resized
    sub-crops introduce bilinear resampling artifacts that trigger false positives.
    """
    if img_rgb is None or img_rgb.size == 0:
        return None
    h, w = img_rgb.shape[:2]
    if min(h, w) < 192:
        return None

    try:
        proc, model = _get_model()
        pil_img = Image.fromarray(img_rgb)
        inputs = proc(images=pil_img, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
            if logits.shape[-1] == 1:
                prob = float(torch.sigmoid(logits).squeeze().item())
            else:
                probs = torch.softmax(logits, dim=-1).squeeze().tolist()
                prob = float(probs[1] if len(probs) > 1 else probs[0])
        return round(prob, 4)
    except Exception as e:
        print(f"[PoseTrust] AI-image diffusion check skipped: {e}")
        return None
