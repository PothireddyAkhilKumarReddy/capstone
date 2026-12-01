"""
PoseTrust — Deepfake Classification Model
EfficientNet-B0 based binary classifier (Real vs Fake).
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


# ── Model Definition ────────────────────────────────────────────────────

class DeepfakeClassifier(nn.Module):
    """EfficientNet-B0 binary classifier for deepfake detection."""

    def __init__(self, num_classes: int = 1, pretrained: bool = False):
        super().__init__()
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install with: pip install timm")

        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            num_classes=0,  # Remove classifier head
        )
        self.feature_dim = self.backbone.num_features  # 1280 for EfficientNet-B0

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

    def get_features(self, x):
        """Get feature embeddings (for GradCAM or other analysis)."""
        return self.backbone(x)


# ── Model Loading ───────────────────────────────────────────────────────

_model = None
_device = None

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "efficientnet_deepfake.pth"


def load_model(model_path: str = None) -> DeepfakeClassifier:
    """Load the trained deepfake detection model."""
    global _model, _device

    if _model is not None:
        return _model

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _model = DeepfakeClassifier(num_classes=1, pretrained=False)

    path = Path(model_path) if model_path else MODEL_PATH

    if path.exists():
        checkpoint = torch.load(str(path), map_location=_device, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            _model.load_state_dict(checkpoint["model_state_dict"])
        else:
            _model.load_state_dict(checkpoint)
        print(f"[PoseTrust] Model loaded from {path}")
    else:
        raise FileNotFoundError(
            f"Model weights not found at {path}. "
            "Train the model using the Colab notebook and place the .pth file in backend/models/"
        )

    _model.to(_device)
    _model.eval()
    return _model


def get_device():
    """Get the current compute device."""
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _device


def predict_face(face_rgb: np.ndarray) -> float:
    """Predict deepfake probability for a single face crop."""
    return predict_faces_batch([face_rgb])[0]


def predict_faces_batch(faces_rgb: list) -> list:
    """
    Predict deepfake probabilities for a batch of face crops in one forward pass.
    Much faster for full-video zero-skip scanning.
    """
    if not faces_rgb:
        return []
    model = load_model()
    device = get_device()

    tensors = torch.stack([preprocess_face(f) for f in faces_rgb]).to(device)
    with torch.no_grad():
        logits = model(tensors)
        probs = torch.sigmoid(logits).squeeze(-1).cpu().tolist()

    if isinstance(probs, float):
        return [probs]
    return [float(p) for p in probs]


def preprocess_face(face_rgb: np.ndarray) -> torch.Tensor:
    """
    Preprocess a face image for model input.
    Applies ImageNet normalization.
    """
    import cv2

    # Ensure 224x224
    if face_rgb.shape[:2] != (224, 224):
        face_rgb = cv2.resize(face_rgb, (224, 224))

    # To float and normalize
    face = face_rgb.astype(np.float32) / 255.0

    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    face = (face - mean) / std

    # HWC -> CHW
    face = np.transpose(face, (2, 0, 1))

    return torch.from_numpy(face)
