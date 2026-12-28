"""
PoseTrust — Versioned Configuration, Validation & Model Integrity Checks
Satisfies CYBER-05 FR-4 (config contracts), NFR-3 (fail-secure trust boundaries),
NFR-5 (config validation), and NT-4 / NT-5 (model/config tamper detection & recovery).
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List

CONFIG_VERSION = "2.1.0"
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
STORAGE_DIR = BASE_DIR / "storage"
LOGS_DIR = STORAGE_DIR / "logs"
MANIFEST_PATH = MODELS_DIR / "model_manifest.json"


def _read_int_env(name: str, default: int, min_val: int, max_val: int) -> int:
    raw = os.environ.get(name, str(default))
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(min_val, min(max_val, val))


def _read_float_env(name: str, default: float, min_val: float, max_val: float) -> float:
    raw = os.environ.get(name, str(default))
    try:
        val = float(raw)
    except ValueError:
        return default
    return max(min_val, min(max_val, val))


class PoseTrustConfig:
    """Validated runtime settings for PoseTrust."""

    version: str = CONFIG_VERSION
    max_upload_mb: int = _read_int_env("POSETRUST_MAX_UPLOAD_MB", 500, 1, 4096)
    min_fullframe_ai_side: int = _read_int_env("POSETRUST_MIN_AI_SIDE", 192, 64, 1024)
    # NT-2 compression / low-resolution / blur quality thresholds
    min_reliable_side: int = _read_int_env("POSETRUST_MIN_RELIABLE_SIDE", 180, 64, 720)
    min_sharpness_laplacian: float = _read_float_env("POSETRUST_MIN_SHARPNESS", 25.0, 1.0, 500.0)
    # NT-1 cross-stream disagreement / uncertainty guardrail
    uncertainty_disagreement_gap: float = _read_float_env("POSETRUST_UNCERTAINTY_GAP", 0.55, 0.25, 0.95)
    # NT-4 strict mode: if True, refuse unsafe verdicts on model hash mismatch
    strict_model_integrity: bool = os.environ.get("POSETRUST_STRICT_INTEGRITY", "1") != "0"
    api_only: bool = os.environ.get("POSETRUST_API_ONLY", "0") == "1"

    @classmethod
    def as_dict(cls) -> Dict[str, Any]:
        return {
            "config_version": cls.version,
            "max_upload_mb": cls.max_upload_mb,
            "min_fullframe_ai_side": cls.min_fullframe_ai_side,
            "min_reliable_side": cls.min_reliable_side,
            "min_sharpness_laplacian": cls.min_sharpness_laplacian,
            "uncertainty_disagreement_gap": cls.uncertainty_disagreement_gap,
            "strict_model_integrity": cls.strict_model_integrity,
            "api_only": cls.api_only,
        }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_integrity(manifest_path: Path = MANIFEST_PATH, models_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    """
    Verify SHA-256 checksums of model weights listed in model_manifest.json.
    Never crashes the service: returns explicit degraded status when missing/tampered (NT-4).
    """
    result: Dict[str, Any] = {
        "verified": True,
        "degraded": False,
        "manifest_version": None,
        "checks": {},
        "issues": [],
    }
    issues: List[str] = result["issues"]

    if not manifest_path.exists():
        result["verified"] = False
        result["degraded"] = True
        issues.append(f"Missing model manifest: {manifest_path.name}")
        return result

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        result["manifest_version"] = manifest.get("schema_version")
    except Exception as e:
        result["verified"] = False
        result["degraded"] = True
        issues.append(f"Invalid model manifest JSON: {e}")
        return result

    for fname, meta in (manifest.get("models") or {}).items():
        fpath = models_dir / fname
        expected = str(meta.get("sha256", "")).lower()
        required = bool(meta.get("required", False))
        if not fpath.exists():
            status = {"exists": False, "match": False, "required": required, "reason": "file_missing"}
            if required:
                result["verified"] = False
                result["degraded"] = True
                issues.append(f"Required model missing: {fname}")
        else:
            actual = _sha256_file(fpath)
            match = (actual == expected) if expected else True
            status = {
                "exists": True,
                "match": match,
                "required": required,
                "expected_sha256": expected[:16] + "..." if expected else None,
                "actual_sha256": actual[:16] + "...",
            }
            if not match:
                result["verified"] = False
                result["degraded"] = True
                issues.append(f"SHA-256 mismatch detected for {fname} (possible tamper or unpinned update)")
        result["checks"][fname] = status

    return result
