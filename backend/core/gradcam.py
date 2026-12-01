"""
PoseTrust — GradCAM Explainability
Generates heatmaps showing which face regions drove the deepfake prediction.
"""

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


def generate_gradcam_heatmap(
    model,
    face_rgb: np.ndarray,
    face_tensor: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """
    Generate a GradCAM heatmap for a face prediction.

    Args:
        model: The DeepfakeClassifier model
        face_rgb: Original RGB face image (224x224, uint8)
        face_tensor: Preprocessed face tensor
        device: Compute device

    Returns:
        Heatmap overlay image (RGB, uint8)
    """
    if not GRADCAM_AVAILABLE:
        return _fallback_heatmap(face_rgb)

    try:
        # Target the last convolutional layer of EfficientNet
        # For timm's EfficientNet-B0, it's model.backbone.conv_head or the last block
        target_layers = [model.backbone.conv_head]

        cam = GradCAM(model=model, target_layers=target_layers)
        try:
            input_tensor = face_tensor.unsqueeze(0).to(device)
            targets = [BinaryClassifierOutputTarget(1)]  # Class 1 = Fake / Manipulation

            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
            grayscale_cam = grayscale_cam[0, :]
        finally:
            if hasattr(cam, "activations_and_grads"):
                cam.activations_and_grads.release()

        # Normalize face for overlay
        face_normalized = face_rgb.astype(np.float32) / 255.0

        # Create overlay
        heatmap_overlay = show_cam_on_image(
            face_normalized, grayscale_cam, use_rgb=True
        )

        return heatmap_overlay

    except Exception as e:
        print(f"[PoseTrust] GradCAM failed: {e}, using fallback")
        return _fallback_heatmap(face_rgb)


def _fallback_heatmap(face_rgb: np.ndarray) -> np.ndarray:
    """
    Generate a simple attention-style heatmap when GradCAM is not available.
    Centers attention on the nose/mouth region (common manipulation area).
    """
    h, w = face_rgb.shape[:2]

    # Focus on center-lower region (nose, mouth, jaw — common deepfake artifacts)
    y_center = int(h * 0.55)
    x_center = w // 2
    sigma = min(h, w) // 3

    y_coords, x_coords = np.mgrid[0:h, 0:w]
    heatmap = np.exp(
        -((x_coords - x_center) ** 2 + (y_coords - y_center) ** 2) / (2 * sigma ** 2)
    )
    heatmap = (heatmap * 255).astype(np.uint8)

    # Apply colormap
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Overlay
    overlay = cv2.addWeighted(face_rgb, 0.6, heatmap_colored, 0.4, 0)
    return overlay
