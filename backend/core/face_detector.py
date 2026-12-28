"""
PoseTrust — Face Detection & Frame Quality Assessment Module
Primary detector: OpenCV YuNet (cv2.FaceDetectorYN, ~230 KB ONNX, fast on CPU).
Fallbacks: MTCNN (facenet-pytorch) -> OpenCV Haar Cascade.
Also provides per-frame Laplacian sharpness/blur and resolution quality checks (NT-2).
"""

from pathlib import Path
from typing import Any, Dict, Tuple
import cv2
import numpy as np
from PIL import Image

YUNET_PATH = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"

_yunet_detector = None
_yunet_available = False
if hasattr(cv2, "FaceDetectorYN") and YUNET_PATH.exists():
    try:
        _yunet_detector = cv2.FaceDetectorYN.create(
            str(YUNET_PATH),
            "",
            (320, 320),
            score_threshold=0.70,
            nms_threshold=0.30,
            top_k=5000,
        )
        _yunet_available = True
    except Exception:
        _yunet_detector = None
        _yunet_available = False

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
HAAR_AVAILABLE = hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data")


def get_active_face_detector_name() -> str:
    if _yunet_available and _yunet_detector is not None:
        if MTCNN_AVAILABLE and _mtcnn is not None:
            return "YuNet (ONNX) / MTCNN / Haar" if HAAR_AVAILABLE else "YuNet (ONNX) / MTCNN"
        return "YuNet (ONNX)"
    if MTCNN_AVAILABLE and _mtcnn is not None:
        return "MTCNN / OpenCV Haar" if HAAR_AVAILABLE else "MTCNN"
    return "OpenCV Haar Cascade" if HAAR_AVAILABLE else "Unavailable"


def _get_haar_cascade():
    global _haar_cascade
    if not HAAR_AVAILABLE:
        return None
    if _haar_cascade is None:
        _haar_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _haar_cascade


def _crop_boxes(image_shape, rgb_image: np.ndarray, raw_boxes) -> Tuple[list, list]:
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


def compute_frame_quality(image_bgr: np.ndarray, min_sharpness: float = 25.0, min_side: int = 180) -> Dict[str, Any]:
    """Measure frame sharpness (Laplacian variance), brightness, and resolution quality."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    low_res = min(h, w) < min_side
    blurry = sharpness < min_sharpness
    return {
        "width": int(w),
        "height": int(h),
        "sharpness": round(sharpness, 2),
        "brightness": round(brightness, 2),
        "is_low_res": bool(low_res),
        "is_blurry": bool(blurry),
        "degraded": bool(low_res or blurry),
    }


def detect_faces(image: np.ndarray, return_boxes: bool = False):
    """
    Detect and crop faces from an image (BGR numpy array).
    Order: YuNet (fast ONNX) -> MTCNN -> OpenCV Haar Cascade.
    """
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    face_crops, valid_boxes = [], []

    # 1. Primary: OpenCV YuNet (fast CPU inference & strong small/angled recall)
    if _yunet_available and _yunet_detector is not None and h > 0 and w > 0:
        try:
            _yunet_detector.setInputSize((w, h))
            _, faces_raw = _yunet_detector.detect(image)
            if faces_raw is not None and len(faces_raw) > 0:
                boxes = [
                    (float(r[0]), float(r[1]), float(r[0] + r[2]), float(r[1] + r[3]))
                    for r in faces_raw
                    if r[14] >= 0.65 and r[2] >= 20 and r[3] >= 20
                ]
                # Sort largest face first so faces[0] tracks primary subject consistently
                boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
                if boxes:
                    face_crops, valid_boxes = _crop_boxes(image.shape, rgb_image, boxes)
        except Exception:
            pass

    # 2. Secondary fallback: MTCNN
    if not face_crops and MTCNN_AVAILABLE and _mtcnn is not None:
        try:
            pil_image = Image.fromarray(rgb_image)
            boxes, probs = _mtcnn.detect(pil_image)
            if boxes is not None and probs is not None:
                high_conf = [b for b, p in zip(boxes, probs) if p is not None and p >= 0.85]
                chosen = high_conf or [b for b, p in zip(boxes, probs) if p is not None and p >= 0.70]
                if chosen:
                    chosen.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
                    face_crops, valid_boxes = _crop_boxes(image.shape, rgb_image, chosen)
        except Exception:
            pass

    # 3. Final fallback: OpenCV Haar cascade (only on OpenCV builds providing CascadeClassifier)
    if not face_crops and HAAR_AVAILABLE:
        cascade = _get_haar_cascade()
        if cascade is not None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            detections = cascade.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
            if len(detections) > 0:
                haar_boxes = [(x, y, x + w_box, y + h_box) for x, y, w_box, h_box in detections]
                haar_boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
                face_crops, valid_boxes = _crop_boxes(image.shape, rgb_image, haar_boxes)

    if return_boxes:
        return face_crops, valid_boxes
    return face_crops
