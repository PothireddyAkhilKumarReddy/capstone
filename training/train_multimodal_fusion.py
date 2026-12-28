"""
PoseTrust (CP-II) — Calibrated Multimodal Fusion Meta-Classifier Trainer
Trains a calibrated Logistic Regression meta-model on per-video modality scores CSV:
    columns: effnet_faceswap, ai_diffusion, vit_fft_fusion, spectral, pose, audio, lip_sync, label

Exports to: backend/models/multimodal_fusion.joblib
Automatically loaded by backend/core/fusion.py (keeping NT-1/NT-2 safety guardrails active).

Usage:
    python training/train_multimodal_fusion.py --csv path/to/modality_scores.csv
"""

import argparse
import csv
import hashlib
from pathlib import Path
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_ORDER = [
    "effnet_faceswap",
    "ai_diffusion",
    "vit_fft_fusion",
    "spectral",
    "pose",
    "audio",
    "lip_sync",
]


def load_csv(csv_path: Path):
    X, y = [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vals = []
            for col in FEATURE_ORDER:
                raw = row.get(col, "")
                if raw is None or str(raw).strip() == "":
                    vals.append(np.nan)
                else:
                    vals.append(float(raw))
            X.append(vals)
            y.append(int(row["label"]))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def main():
    parser = argparse.ArgumentParser(description="Train calibrated multimodal fusion classifier")
    parser.add_argument("--csv", required=True, help="CSV with modality score columns and label (0/1)")
    parser.add_argument("--out", default="backend/models/multimodal_fusion.joblib")
    args = parser.parse_args()

    X, y = load_csv(Path(args.csv))
    if len(X) < 20 or len(set(y.tolist())) < 2:
        raise SystemExit(f"Need >=20 labeled rows with both classes 0 and 1; found {len(X)}.")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    base = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    clf = CalibratedClassifierCV(base, method="sigmoid", cv=min(5, max(2, int(np.min(np.bincount(y_tr))))))
    clf.fit(X_tr, y_tr)

    probs = clf.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.5).astype(int)
    auc = float(roc_auc_score(y_te, probs))
    print(f"Held-out Multimodal Fusion ROC-AUC: {auc:.4f}")
    print(classification_report(y_te, preds, target_names=["Real", "Fake"]))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"features": FEATURE_ORDER, "model": clf, "val_auc": round(auc, 4)}, str(out_path))
    print(f"Saved -> {out_path}")
    print("SHA-256:", hashlib.sha256(out_path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
