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
    # Convert BGR to RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_image)

    if MTCNN_AVAILABLE and _mtcnn is not None:
        boxes, probs = _mtcnn.detect(pil_image)

        if boxes is None:
            return ([], []) if return_boxes else []

        face_crops = []
        valid_boxes = []

        for box, prob in zip(boxes, probs):
            if prob < 0.9:  # confidence threshold
                continue

            x1, y1, x2, y2 = [int(b) for b in box]
            h, w = image.shape[:2]

            # Add margin
            margin = int(0.2 * max(x2 - x1, y2 - y1))
            x1 = max(0, x1 - margin)
            y1 = max(0, y1 - margin)
            x2 = min(w, x2 + margin)
            y2 = min(h, y2 + margin)

            face = rgb_image[y1:y2, x1:x2]
            if face.size == 0:
                continue

            # Resize to 224x224
            face_resized = cv2.resize(face, (224, 224))
            face_crops.append(face_resized)
            valid_boxes.append((x1, y1, x2, y2))

        if return_boxes:
            return face_crops, valid_boxes
        return face_crops

    else:
        # Fallback: use OpenCV Haar cascade
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        detections = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

        face_crops = []
        valid_boxes = []

        for x, y, w_box, h_box in detections:
            margin = int(0.2 * max(w_box, h_box))
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(image.shape[1], x + w_box + margin)
            y2 = min(image.shape[0], y + h_box + margin)

            face = rgb_image[y1:y2, x1:x2]
            if face.size == 0:
                continue

            face_resized = cv2.resize(face, (224, 224))
            face_crops.append(face_resized)
            valid_boxes.append((x1, y1, x2, y2))

        if return_boxes:
            return face_crops, valid_boxes
        return face_crops
