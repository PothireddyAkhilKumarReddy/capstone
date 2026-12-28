"""
PoseTrust — GradCAM Explainability
Generates both standalone raw activation heatmaps and face-overlay attribution maps
showing which facial regions drove the Manipulation (class 1) logit.
"""

from typing import Tuple
import cv2
import numpy as np
import torch

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
    GRADCAM_AVAILABLE = True
except ImportError:
    GRADCAM_AVAILABLE = False


def generate_gradcam_artifacts(
    model,
    face_rgb: np.ndarray,
    face_tensor: torch.Tensor,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate (raw_heatmap_rgb, overlay_rgb) for a face crop targeting class 1 (Fake / Manipulation).
    """
    if not GRADCAM_AVAILABLE:
        return _fallback_artifacts(face_rgb)

    try:
        target_layers = [model.backbone.conv_head]
        cam = GradCAM(model=model, target_layers=target_layers)
        try:
            input_tensor = face_tensor.unsqueeze(0).to(device)
            targets = [BinaryClassifierOutputTarget(1)]  # Class 1 = Fake / Manipulation
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
        finally:
            if hasattr(cam, "activations_and_grads"):
                cam.activations_and_grads.release()

        heat_u8 = np.clip(grayscale_cam * 255.0, 0, 255).astype(np.uint8)
        raw_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)

        face_normalized = face_rgb.astype(np.float32) / 255.0
        overlay_rgb = show_cam_on_image(face_normalized, grayscale_cam, use_rgb=True)
        return raw_rgb, overlay_rgb
    except Exception as e:
        print(f"[PoseTrust] GradCAM failed: {e}, using fallback")
        return _fallback_artifacts(face_rgb)


def generate_gradcam_heatmap(
    model,
    face_rgb: np.ndarray,
    face_tensor: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Backward-compatible wrapper returning only the overlay image."""
    _, overlay = generate_gradcam_artifacts(model, face_rgb, face_tensor, device)
    return overlay


def _fallback_artifacts(face_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Generate simple center-lower attention heatmap when GradCAM is unavailable."""
    h, w = face_rgb.shape[:2]
    y_center = int(h * 0.55)
    x_center = w // 2
    sigma = min(h, w) // 3
    y_coords, x_coords = np.mgrid[0:h, 0:w]
    heatmap = np.exp(-((x_coords - x_center) ** 2 + (y_coords - y_center) ** 2) / (2 * sigma ** 2))
    heatmap = (heatmap * 255).astype(np.uint8)
    raw_bgr = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(face_rgb, 0.6, raw_rgb, 0.4, 0)
    return raw_rgb, overlay
