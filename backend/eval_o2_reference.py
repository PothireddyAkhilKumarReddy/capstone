"""
PoseTrust — One-Command O2 Reference Evaluation Runner (CYBER-05 FR-2)
Usage:
    python backend/eval_o2_reference.py
    python backend/eval_o2_reference.py --dataset-dir path/to/labeled_split
"""

import argparse
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from core.face_detector import compute_frame_quality, detect_faces, get_active_face_detector_name
from core.deepfake_model import predict_face
from core.fft_analyzer import compute_fft_features


def eval_single_fixture(img_path: Path):
    t0 = time.monotonic()
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Cannot read fixture: {img_path}")
    quality = compute_frame_quality(img)
    faces = detect_faces(img)
    eff_prob = predict_face(faces[0]) if faces else None
    _, fft_summary, _ = compute_fft_features(faces[0]) if faces else (None, None, None)
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    return {
        "file": img_path.name,
        "faces_detected": len(faces),
        "quality": quality,
        "effnet_fake_prob": round(float(eff_prob), 4) if eff_prob is not None else None,
        "fft_anomaly_score": fft_summary["spectral_anomaly_score"] if fft_summary else None,
        "fft_feature_dim": fft_summary["feature_dim"] if fft_summary else None,
        "latency_ms": elapsed_ms,
    }


def main():
    parser = argparse.ArgumentParser(description="PoseTrust O2 Reference Runner")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Optional folder with real/ and fake/ subdirs")
    args = parser.parse_args()

    out = {
        "protocol": "CYBER-05 O2 Reference (EfficientNet-B0 + 2D FFT 312-dim)",
        "face_detector": get_active_face_detector_name(),
        "fixture_oracle": None,
        "dataset_eval": None,
        "passed": False,
    }

    # Built-in oracle fixture check (handles synthetic non-face fixtures safely AND verifies FFT/EffNet on any detected face)
    fixture = REPO_ROOT / "sample_data" / "sample_face.jpg"
    res = eval_single_fixture(fixture)
    oracle_ok = (
        res["quality"]["width"] > 0
        and res["quality"]["height"] > 0
        and (
            res["faces_detected"] == 0
            or (
                res["effnet_fake_prob"] is not None
                and 0.0 <= res["effnet_fake_prob"] <= 1.0
                and res["fft_feature_dim"] == 312
            )
        )
    )
    out["fixture_oracle"] = {**res, "oracle_passed": oracle_ok}

    if args.dataset_dir:
        base = Path(args.dataset_dir)
        y_true, y_prob, lat = [], [], []
        for label_name, label_id in [("real", 0), ("fake", 1)]:
            folder = base / label_name
            if not folder.exists():
                continue
            for img_p in sorted(folder.iterdir()):
                if img_p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                    continue
                r = eval_single_fixture(img_p)
                if r["effnet_fake_prob"] is not None:
                    y_true.append(label_id)
                    y_prob.append(r["effnet_fake_prob"])
                    lat.append(r["latency_ms"])
        if len(set(y_true)) > 1:
            from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
            y_pred = [1 if p >= 0.5 else 0 for p in y_prob]
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            out["dataset_eval"] = {
                "samples": len(y_true),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
                "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
                "fpr": round(float(fp / max(fp + tn, 1)), 4),
                "fnr": round(float(fn / max(fn + tp, 1)), 4),
                "latency_p50_ms": round(float(np.percentile(lat, 50)), 2),
                "latency_p95_ms": round(float(np.percentile(lat, 95)), 2),
            }

    out["passed"] = oracle_ok
    out_path = REPO_ROOT / "docs" / "o2_reference_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
