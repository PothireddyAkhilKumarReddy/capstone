"""
PoseTrust — Frozen ViT-B/16 Spatial Feature Extractor
Extracts 768-dimensional spatial embeddings and combines with 312-dim FFT features
to form the 1,080-dim Spatial-Frequency Fusion vector (Section 4.6 / Eq. 4.1-4.3).
"""

from typing import Optional
import cv2
import numpy as np
import torch

_vit_model = None
_vit_device = None


def _get_vit():
    global _vit_model, _vit_device
    if _vit_model is not None:
        return _vit_model, _vit_device

    import timm

    _vit_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _vit_model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
    _vit_model.to(_vit_device)
    _vit_model.eval()
    return _vit_model, _vit_device


def extract_vit_features(face_rgb: np.ndarray) -> Optional[np.ndarray]:
    """
    Extract 768-dim ViT-B/16 embedding from a 224x224 RGB face image.
    Returns None if weights cannot be loaded (e.g., offline environment).
    """
    try:
        model, device = _get_vit()
        img = cv2.resize(face_rgb, (224, 224)) if face_rgb.shape[:2] != (224, 224) else face_rgb
        x = img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = np.transpose((x - mean) / std, (2, 0, 1))
        tensor = torch.from_numpy(x).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model(tensor).cpu().numpy().flatten().astype(np.float32)
        return feat
    except Exception as e:
        print(f"[PoseTrust] ViT-B/16 feature extraction skipped: {e}")
        return None
