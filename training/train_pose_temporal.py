"""
PoseTrust (CP-II) — Temporal Pose Sequence Classifier Trainer (BiGRU)
Trains a real PyTorch sequence model over RTMW 17-body-joint normalized trajectories
exported as pose_landmarks.json / CSV folders:
    <data_dir>/real/*.json
    <data_dir>/fake/*.json

Saves checkpoint to: backend/models/pose_temporal_gru.pth
Automatically loaded by backend/core/pose_estimator.py when present.

Usage:
    python training/train_pose_temporal.py --data-dir path/to/pose_sequences --epochs 20
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split


class TemporalPoseBiGRU(nn.Module):
    """Bidirectional GRU over 17 COCO joints: [x, y, vx, vy] = 68 features per frame."""

    def __init__(self, input_dim: int = 68, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        pooled = out.mean(dim=1)
        return self.head(pooled)


def sequence_to_features(frames_kps: List[List[List[float]]], max_len: int = 60) -> np.ndarray:
    """Convert list of (17, 3) keypoints into padded (max_len, 68) [x, y, vx, vy] array."""
    arr = np.array([[[p[0], p[1]] for p in kp[:17]] for kp in frames_kps if len(kp) >= 17], dtype=np.float32)
    if len(arr) < 3:
        return np.zeros((max_len, 68), dtype=np.float32)

    sh_mid = (arr[:, 5:6, :] + arr[:, 6:7, :]) / 2.0
    sh_w = np.linalg.norm(arr[:, 5, :] - arr[:, 6, :], axis=-1)
    scale = float(max(np.median(sh_w), 0.10))
    norm_xy = (arr - sh_mid) / scale
    vel_xy = np.diff(norm_xy, axis=0, prepend=norm_xy[:1])
    feats = np.concatenate([norm_xy, vel_xy], axis=-1).reshape(len(norm_xy), 68)

    if len(feats) >= max_len:
        idxs = np.linspace(0, len(feats) - 1, max_len, dtype=int)
        return feats[idxs]
    padded = np.zeros((max_len, 68), dtype=np.float32)
    padded[: len(feats)] = feats
    return padded


class PoseSeqDataset(Dataset):
    def __init__(self, items: List[Tuple[np.ndarray, int]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        x, y = self.items[idx]
        return torch.from_numpy(x), torch.tensor([float(y)], dtype=torch.float32)


def load_pose_dataset(data_dir: Path, max_len: int = 60) -> List[Tuple[np.ndarray, int]]:
    items = []
    for cls_name, label in [("real", 0), ("fake", 1)]:
        cls_dir = data_dir / cls_name
        if not cls_dir.exists():
            continue
        for jf in sorted(cls_dir.glob("*.json")):
            obj = json.loads(jf.read_text(encoding="utf-8"))
            if "skeleton_frames" in obj:
                seq = [f["keypoints"] for f in obj["skeleton_frames"] if f.get("detected")]
            elif "keypoints_norm" in obj:
                seq = [obj["keypoints_norm"]]
            else:
                continue
            if len(seq) >= 3:
                items.append((sequence_to_features(seq, max_len=max_len), label))
    return items


def main():
    parser = argparse.ArgumentParser(description="Train PoseTrust Temporal Pose BiGRU")
    parser.add_argument("--data-dir", required=True, help="Directory with real/ and fake/ JSON sequences")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-len", type=int, default=60)
    parser.add_argument("--out", default="backend/models/pose_temporal_gru.pth")
    args = parser.parse_args()

    items = load_pose_dataset(Path(args.data_dir), max_len=args.max_len)
    if len(items) < 10 or len({y for _, y in items}) < 2:
        raise SystemExit(f"Need >=10 labeled sequences across both real/ and fake/ classes; found {len(items)}.")

    labels = [y for _, y in items]
    train_items, val_items = train_test_split(items, test_size=0.2, random_state=42, stratify=labels)
    train_loader = DataLoader(PoseSeqDataset(train_items), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(PoseSeqDataset(val_items), batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalPoseBiGRU().to(device)
    n_real = sum(1 for _, y in train_items if y == 0)
    n_fake = sum(1 for _, y in train_items if y == 1)
    pos_w = torch.tensor([n_real / max(n_fake, 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_auc = 0.0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        probs, ys = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                p = torch.sigmoid(model(xb.to(device))).cpu().numpy().flatten()
                probs.extend(p)
                ys.extend(yb.numpy().flatten().astype(int))
        auc = float(roc_auc_score(ys, probs)) if len(set(ys)) > 1 else 0.5
        print(f"Epoch {epoch:02d}/{args.epochs} | val_auc={auc:.4f}")
        if auc >= best_auc:
            best_auc = auc
            torch.save({
                "model_arch": "TemporalPoseBiGRU",
                "input_dim": 68,
                "max_len": args.max_len,
                "val_auc": round(auc, 4),
                "model_state_dict": model.state_dict(),
            }, str(out_path))

    preds = [1 if p >= 0.5 else 0 for p in probs]
    print(f"\nSaved best BiGRU ({best_auc:.4f} AUC) -> {out_path}")
    print("SHA-256:", hashlib.sha256(out_path.read_bytes()).hexdigest())
    print(classification_report(ys, preds, target_names=["Real", "Fake"]))


if __name__ == "__main__":
    main()
