"""
PoseTrust — Forensic PDF & JSON Report Export Routes
"""

import json
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from core.report_generator import generate_pdf_report
from db.database import get_analysis_result

router = APIRouter(prefix="/api/report", tags=["Reports"])


@router.get("/{evidence_id}/pdf")
def download_pdf_report(evidence_id: str):
    res = get_analysis_result(evidence_id)
    if not res:
        raise HTTPException(status_code=404, detail="Analysis results not found.")

    pdf_bytes = generate_pdf_report(res)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="PoseTrust_Report_{evidence_id}.pdf"'
        },
    )


@router.get("/{evidence_id}/json")
def download_json_report(evidence_id: str):
    res = get_analysis_result(evidence_id)
    if not res:
        raise HTTPException(status_code=404, detail="Analysis results not found.")

    payload = json.dumps(res, indent=2, default=str)
    return Response(
        content=payload,
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="PoseTrust_Report_{evidence_id}.json"'
        },
    )
