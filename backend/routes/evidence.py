"""
PoseTrust — Evidence Intake & SHA-256 Duplicate Detection Routes
"""

import hashlib
import os
import uuid
from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile

from db.database import find_by_sha256, get_evidence, register_evidence

router = APIRouter(prefix="/api/evidence", tags=["Evidence"])

UPLOADS_DIR = Path(__file__).resolve().parent.parent / "storage" / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_MB = int(os.environ.get("POSETRUST_MAX_UPLOAD_MB", "500"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024


@router.post("/upload")
async def upload_evidence(file: UploadFile = File(...)):
    """Register an uploaded image or video, compute SHA-256, and check for duplicates."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    ext = Path(file.filename).suffix.lower()
    if ext in ALLOWED_IMAGE_EXT:
        media_type = "image"
    elif ext in ALLOWED_VIDEO_EXT:
        media_type = "video"
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: images and videos.",
        )

    sha256_obj = hashlib.sha256()
    total_bytes = 0
    tmp_path = UPLOADS_DIR / f"tmp-{uuid.uuid4().hex}{ext}"
    try:
        with open(tmp_path, "wb") as f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                sha256_obj.update(chunk)
                f.write(chunk)
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum allowed size ({MAX_UPLOAD_MB} MB).",
                    )

        if total_bytes == 0:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        sha256_hash = sha256_obj.hexdigest()
        file_size_mb = round(total_bytes / (1024 * 1024), 3)

        # Duplicate check
        existing = find_by_sha256(sha256_hash)
        is_duplicate = existing is not None
        duplicate_of = existing["evidence_id"] if existing else None

        evidence_id = f"PT-{sha256_hash[:8].upper()}-{uuid.uuid4().hex[:4].upper()}"
        stored_path = UPLOADS_DIR / f"{evidence_id}{ext}"
        tmp_path.replace(stored_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    record = register_evidence(
        evidence_id=evidence_id,
        file_name=file.filename,
        media_type=media_type,
        file_ext=ext,
        file_size_mb=file_size_mb,
        sha256_hash=sha256_hash,
        stored_path=str(stored_path),
        is_duplicate=is_duplicate,
        duplicate_of=duplicate_of,
    )

    return {
        **record,
        "media_url": f"/uploads/{evidence_id}{ext}",
    }


@router.get("/{evidence_id}")
def get_evidence_record(evidence_id: str):
    rec = get_evidence(evidence_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Evidence ID not found.")
    return {
        **rec,
        "media_url": f"/uploads/{evidence_id}{rec['file_ext']}",
    }
