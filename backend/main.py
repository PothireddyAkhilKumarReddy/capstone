"""
PoseTrust — FastAPI Backend Entry Point
Serves:
  - REST API (/api/*)
  - Generated forensic artifacts (/artifacts/*)
  - Uploaded evidence media (/uploads/*)
  - Separated Frontend static web app (/) when running locally or via ngrok
"""

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from config import PoseTrustConfig, verify_model_integrity
from core.deepfake_model import MODEL_PATH
from core.face_detector import get_active_face_detector_name
from core.telemetry import emit_event, read_telemetry_summary
from db.database import init_db, recover_stale_jobs
from routes import analyze, evidence, history, reports

BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
ARTIFACTS_DIR = STORAGE_DIR / "artifacts"
FRONTEND_DIR = BASE_DIR.parent / "frontend"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

_STARTUP_INTEGRITY = {"verified": False, "degraded": True, "issues": ["Not checked yet"]}
_LAST_RECOVERY_MS = 0.0
_RECOVERED_JOBS_COUNT = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _STARTUP_INTEGRITY, _LAST_RECOVERY_MS, _RECOVERED_JOBS_COUNT
    t0 = time.monotonic()
    init_db()
    _RECOVERED_JOBS_COUNT = recover_stale_jobs()
    _STARTUP_INTEGRITY = verify_model_integrity()
    _LAST_RECOVERY_MS = round((time.monotonic() - t0) * 1000.0, 2)
    emit_event(
        "recovery_check",
        severity="warning" if _STARTUP_INTEGRITY.get("degraded") else "info",
        payload={
            "recovered_stale_jobs": _RECOVERED_JOBS_COUNT,
            "integrity_verified": _STARTUP_INTEGRITY.get("verified"),
            "degraded": _STARTUP_INTEGRITY.get("degraded"),
            "issues": _STARTUP_INTEGRITY.get("issues"),
            "recovery_ms": _LAST_RECOVERY_MS,
        },
    )
    yield


app = FastAPI(
    title="PoseTrust Forensic API",
    description="Explainable Audio-Visual & Whole-Body Pose Deepfake Detection API",
    version="2.0.0",
    lifespan=lifespan,
)

# Allow Vercel frontend & local dev origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    from fastapi.responses import Response
    return Response(status_code=204)


_MODEL_INFO_CACHE = None


def _get_primary_checkpoint_info() -> dict:
    """Inspect efficientnet_deepfake.pth metadata once (cached) without holding GPU/RAM."""
    global _MODEL_INFO_CACHE
    if _MODEL_INFO_CACHE is not None:
        return _MODEL_INFO_CACHE

    info = {
        "exists": MODEL_PATH.exists(),
        "file_name": MODEL_PATH.name,
        "size_mb": None,
        "total_params": None,
        "tensor_count": None,
        "epoch": None,
        "val_acc": None,
        "val_auc": None,
        "val_loss": None,
        "model_arch": "efficientnet_b0",
        "img_size": 224,
        "pos_weight": None,
    }
    if MODEL_PATH.exists():
        try:
            import torch

            info["size_mb"] = round(MODEL_PATH.stat().st_size / (1024 * 1024), 2)
            ckpt = torch.load(str(MODEL_PATH), map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                sd = ckpt.get("model_state_dict", ckpt)
                info["epoch"] = ckpt.get("epoch")
                info["val_acc"] = round(float(ckpt["val_acc"]), 4) if ckpt.get("val_acc") is not None else None
                info["val_auc"] = round(float(ckpt["val_auc"]), 4) if ckpt.get("val_auc") is not None else None
                info["val_loss"] = round(float(ckpt["val_loss"]), 4) if ckpt.get("val_loss") is not None else None
                info["model_arch"] = ckpt.get("model_arch", "efficientnet_b0")
                info["img_size"] = ckpt.get("img_size", 224)
                info["pos_weight"] = round(float(ckpt["pos_weight"]), 4) if ckpt.get("pos_weight") is not None else None
            else:
                sd = ckpt
            info["tensor_count"] = len(sd)
            info["total_params"] = int(sum(t.numel() for t in sd.values() if hasattr(t, "numel")))
        except Exception as e:
            info["error"] = str(e)

    _MODEL_INFO_CACHE = info
    return info


@app.get("/api/health")
def health_check():
    return {
        "status": "degraded" if _STARTUP_INTEGRITY.get("degraded") else "online",
        "version": "2.1.0",
        "model_loaded": MODEL_PATH.exists(),
        "model_path": MODEL_PATH.name,
        "integrity_verified": _STARTUP_INTEGRITY.get("verified"),
        "face_detector": get_active_face_detector_name(),
    }


@app.get("/api/system/status")
def system_status():
    """Expose versioned config, model SHA-256 verification, recovery stats, and telemetry (FR-4 / NFR-6)."""
    return {
        "config": PoseTrustConfig.as_dict(),
        "model_integrity": _STARTUP_INTEGRITY,
        "face_detector": get_active_face_detector_name(),
        "last_recovery_ms": _LAST_RECOVERY_MS,
        "recovered_stale_jobs": _RECOVERED_JOBS_COUNT,
        "telemetry": read_telemetry_summary(max_recent=15),
    }


@app.get("/api/telemetry")
def get_telemetry(limit: int = 25):
    return read_telemetry_summary(max_recent=max(1, min(limit, 200)))


@app.get("/api/models")
def get_models_info():
    """Return live primary checkpoint metadata, evidence manifest, and full multimodal specification."""
    import json as _json
    ckpt = _get_primary_checkpoint_info()
    ev_path = MODEL_PATH.parent / "evidence_manifest.json"
    evidence_manifest = None
    if ev_path.exists():
        try:
            evidence_manifest = _json.loads(ev_path.read_text(encoding="utf-8"))
        except Exception:
            evidence_manifest = None
    return {
        "primary_checkpoint": ckpt,
        "evidence_manifest": evidence_manifest,
        "pipeline_models": [
            {
                "name": "YuNet + MTCNN + Haar Fallback",
                "source": "face_detection_yunet_2023mar.onnx / facenet-pytorch / OpenCV",
                "role": "Face detection & alignment + frame quality",
                "spec": "224×224 RGB crop, 20% margin, Laplacian blur check",
                "mode": "YuNet primary (fast CPU) → MTCNN → Haar fallback",
            },
            {
                "name": "EfficientNet-B0",
                "source": ckpt["file_name"],
                "role": "Face-swap binary classifier",
                "spec": f"{ckpt['img_size']}×{ckpt['img_size']} RGB → 1 logit (Real/Fake)",
                "mode": "Zero-skip batched (32 faces/pass)",
            },
            {
                "name": "CommunityForensics ViT",
                "source": "buildborderless/CommunityForensics-DeepfakeDet-ViT",
                "role": "Full-frame AI-generation detector (CVPR 2025)",
                "spec": "384×384 ViT-Small (4,803 generators)",
                "mode": "Unmodified full frames ≥192px (max 4/video)",
            },
            {
                "name": "Grad-CAM",
                "source": "pytorch-grad-cam",
                "role": "3-panel visual explainability (XAI)",
                "spec": "Original | Raw Heatmap | Overlay (conv_head)",
                "mode": "BinaryClassifierOutputTarget(1) [Fake class]",
            },
            {
                "name": "2D FFT Spectral Analyzer",
                "source": "NumPy / OpenCV",
                "role": "Frequency-domain artifact scoring",
                "spec": "128×128 Hann-windowed → 312-dim vector",
                "mode": "32 radial + 12 angular + 4 band + 8 stats + 256 pool",
            },
            {
                "name": "ViT-B/16 + 2D FFT Fusion",
                "source": "timm (vit_base_patch16_224) + vit_fft_fusion.joblib",
                "role": "1,080-dim spatial-frequency classification",
                "spec": "768-d ViT-B/16 + 312-d FFT → 1,080-d LogisticRegression",
                "mode": "Active on representative keyframes (max 4/video)",
            },
            {
                "name": "RTMW / RTMLib Lightweight",
                "source": "rtmlib + ONNX Runtime (CPU)",
                "role": "Whole-body pose & lip geometry",
                "spec": "133 keypoints (17 body, 6 foot, 68 face, 42 hand)",
                "mode": "Lightweight mode @ ~5 FPS (conf ≥0.4)",
            },
            {
                "name": "TemporalPoseBiGRU",
                "source": "pose_temporal_gru.pth",
                "role": "Temporal body-motion anomaly classifier",
                "spec": "60-frame × 68-dim (17 joints pos+vel) → BiGRU → 1 logit",
                "mode": "Gated on ≥50% frames with visible shoulders (conf ≥0.4)",
            },
            {
                "name": "Wav2Vec2 Audio Classifier",
                "source": "mo-thecreator/Deepfake-audio-detection",
                "role": "AI-cloned / TTS speech detection",
                "spec": "16 kHz mono WAV (up to 3 × 6s chunks)",
                "mode": "Gated by active speech energy",
            },
            {
                "name": "Lag-Swept Lip-Voice Sync",
                "source": "librosa + RTMW 20-pt MAR",
                "role": "Audio-visual desync detection",
                "spec": "RMS energy vs Mouth Aspect Ratio velocity",
                "mode": "Cross-correlation lag sweep [-3 .. +3] frames",
            },
            {
                "name": "Calibrated Multimodal Fusion",
                "source": "multimodal_fusion.joblib (MAVOS-DD)",
                "role": "Meta-classifier + fail-secure degraded mode",
                "spec": "7-feature calibrated LR (pose+audio active) + heuristic fallback",
                "mode": "NT-1 disagreement flags + NT-2 conf cap ≤0.45",
            },
            {
                "name": "SHA-256 Chain of Custody",
                "source": "hashlib (evidence.py / hash_utils.py)",
                "role": "File integrity & duplicate detection",
                "spec": "64-hex digest + deterministic report_hash",
                "mode": "1 MB chunked streaming upload",
            },
        ],
    }


app.include_router(evidence.router)
app.include_router(analyze.router)
app.include_router(history.router)
app.include_router(reports.router)

app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/artifacts", StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts")

# Serve frontend locally on "/" so 1 command + 1 ngrok tunnel serves the whole app
if FRONTEND_DIR.exists() and os.environ.get("POSETRUST_API_ONLY", "0") != "1":
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
