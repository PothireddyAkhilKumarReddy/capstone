"""
PoseTrust — Evidence Registry & Comparison Routes
"""

import os
import shutil
from pathlib import Path
from fastapi import APIRouter, HTTPException
from db.database import delete_evidence, get_analysis_result, get_evidence, list_history

router = APIRouter(prefix="/api/history", tags=["History"])
ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "storage" / "artifacts"


@router.get("")
def get_history(limit: int = 50):
    return {"items": list_history(limit=limit)}


@router.get("/compare/{id_a}/{id_b}")
def compare_investigations(id_a: str, id_b: str):
    a = get_analysis_result(id_a)
    b = get_analysis_result(id_b)
    if not a or not b:
        raise HTTPException(status_code=404, detail="One or both analysis records not found.")
    return {"left": a, "right": b}


@router.delete("/{evidence_id}")
def remove_evidence(evidence_id: str):
    ev = get_evidence(evidence_id)
    deleted = delete_evidence(evidence_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Evidence record not found.")
    if ev and ev.get("stored_path") and os.path.exists(ev["stored_path"]):
        try:
            os.remove(ev["stored_path"])
        except Exception:
            pass
    shutil.rmtree(ARTIFACTS_DIR / evidence_id, ignore_errors=True)
    return {"deleted": True, "evidence_id": evidence_id}
