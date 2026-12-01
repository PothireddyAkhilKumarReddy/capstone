"""
PoseTrust — Async Analysis & Job Polling Routes
"""

import uuid
from datetime import datetime, timezone
from typing import Optional
from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

from core.detector import DeepfakeDetector
from core.hash_utils import hash_result
from db.database import (
    get_analysis_result,
    get_evidence,
    get_job,
    save_analysis_result,
    upsert_job,
)

router = APIRouter(prefix="/api", tags=["Analysis"])

_detector: Optional[DeepfakeDetector] = None


def get_detector() -> DeepfakeDetector:
    global _detector
    if _detector is None:
        _detector = DeepfakeDetector()
    return _detector


class AnalyzeOptions(BaseModel):
    sampling_mode: str = "all"
    target_fps: float = 2.0
    max_frames: int = 16
    enable_fft: bool = True
    enable_vit: bool = False
    enable_pose: bool = True
    enable_audio: bool = True
    enable_gradcam: bool = True
    enable_ai_gen: bool = True


def _run_analysis_task(job_id: str, evidence_id: str, options: dict) -> None:
    try:
        ev = get_evidence(evidence_id)
        if not ev:
            upsert_job(job_id, evidence_id, "failed", 0, "init", "Evidence not found", "Evidence not found")
            return

        upsert_job(job_id, evidence_id, "running", 5, "init", "Loading ML models...")
        detector = get_detector()

        def on_progress(pct: int, stage: str, msg: str) -> None:
            upsert_job(job_id, evidence_id, "running", pct, stage, msg)

        results = detector.analyze_media(
            file_path=ev["stored_path"],
            evidence_id=evidence_id,
            is_video=(ev["media_type"] == "video"),
            options=options,
            progress_callback=on_progress,
        )

        results["file_name"] = ev["file_name"]
        results["file_size_mb"] = ev["file_size_mb"]
        results["file_hash"] = ev["sha256_hash"]
        results["is_duplicate"] = bool(ev["is_duplicate"])
        results["duplicate_of"] = ev["duplicate_of"]
        results["media_url"] = f"/uploads/{evidence_id}{ev['file_ext']}"
        results["analysis_timestamp"] = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

        r_hash = hash_result(results)
        results["report_hash"] = r_hash
        save_analysis_result(evidence_id, results, r_hash)

        upsert_job(job_id, evidence_id, "completed", 100, "completed", "Analysis complete!")

    except Exception as e:
        upsert_job(job_id, evidence_id, "failed", 0, "error", "Analysis failed", str(e))


@router.post("/analyze/{evidence_id}")
def start_analysis(evidence_id: str, options: AnalyzeOptions, background_tasks: BackgroundTasks):
    ev = get_evidence(evidence_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Evidence ID not found.")

    job_id = f"JOB-{uuid.uuid4().hex[:10].upper()}"
    upsert_job(job_id, evidence_id, "queued", 0, "queued", "Queued for multimodal analysis...")
    background_tasks.add_task(_run_analysis_task, job_id, evidence_id, options.model_dump())

    return {"job_id": job_id, "evidence_id": evidence_id, "status": "queued"}


@router.get("/jobs/{job_id}")
def poll_job(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job ID not found.")
    return job


@router.get("/results/{evidence_id}")
def fetch_results(evidence_id: str):
    res = get_analysis_result(evidence_id)
    if not res:
        raise HTTPException(status_code=404, detail="Analysis results not found.")
    return res
