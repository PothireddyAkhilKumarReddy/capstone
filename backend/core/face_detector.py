"""
PoseTrust — Face Detection Module
Uses MTCNN for face detection and alignment.
"""

import cv2
import numpy as np
from PIL import Image

try:
    from facenet_pytorch import MTCNN
    import torch

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _mtcnn = MTCNN(
        image_size=224,
        margin=40,
        min_face_size=40,
        thresholds=[0.6, 0.7, 0.7],
        factor=0.709,
        post_process=False,
        device=DEVICE,
        keep_all=True,
    )
    MTCNN_AVAILABLE = True
except ImportError:
    MTCNN_AVAILABLE = False
    _mtcnn = None
    DEVICE = None


_haar_cascade = None


def _get_haar_cascade():
    global _haar_cascade
    if _haar_cascade is None:
        _haar_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _haar_cascade


def _crop_boxes(image_shape, rgb_image: np.ndarray, raw_boxes) -> tuple:
    """Apply 20% margin expansion and resize valid boxes to 224x224 RGB crops."""
    h, w = image_shape[:2]
    face_crops = []
    valid_boxes = []

    for x1, y1, x2, y2 in raw_boxes:
        margin = int(0.2 * max(x2 - x1, y2 - y1))
        cx1 = max(0, int(x1) - margin)
        cy1 = max(0, int(y1) - margin)
        cx2 = min(w, int(x2) + margin)
        cy2 = min(h, int(y2) + margin)

        face = rgb_image[cy1:cy2, cx1:cx2]
        if face.size == 0:
            continue

        face_crops.append(cv2.resize(face, (224, 224)))
        valid_boxes.append((cx1, cy1, cx2, cy2))

    return face_crops, valid_boxes


def detect_faces(image: np.ndarray, return_boxes: bool = False):
    """
    Detect and crop faces from an image.

    Args:
        image: BGR numpy array (OpenCV format)
        return_boxes: If True, also return bounding boxes

    Returns:
        List of face crops (RGB, 224x224 numpy arrays)
        Optionally: list of (x1, y1, x2, y2) boxes
    """
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    face_crops, valid_boxes = [], []

    if MTCNN_AVAILABLE and _mtcnn is not None:
        pil_image = Image.fromarray(rgb_image)
        boxes, probs = _mtcnn.detect(pil_image)
        if boxes is not None and probs is not None:
            # Prefer high-confidence faces (>=0.85), relaxing to 0.70 for blurry video frames
            high_conf = [b for b, p in zip(boxes, probs) if p is not None and p >= 0.85]
            chosen = high_conf or [b for b, p in zip(boxes, probs) if p is not None and p >= 0.70]
            if chosen:
                face_crops, valid_boxes = _crop_boxes(image.shape, rgb_image, chosen)

    # Fall back to OpenCV Haar cascade whenever MTCNN is unavailable or missed a face
    if not face_crops:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detections = _get_haar_cascade().detectMultiScale(gray, 1.1, 5, minSize=(48, 48))
        if len(detections) > 0:
            haar_boxes = [(x, y, x + w_box, y + h_box) for x, y, w_box, h_box in detections]
            face_crops, valid_boxes = _crop_boxes(image.shape, rgb_image, haar_boxes)

    if return_boxes:
        return face_crops, valid_boxes
    return face_crops
