"""
PoseTrust — Forensic PDF Report Generator
Generates an official multimodal digital forensics examination report
aligned with the PoseTrust report schema & SHA-256 chain of custody.
"""

import hashlib
import json
from datetime import datetime, timezone
from fpdf import FPDF


def _pdf_safe(text: str) -> str:
    """Ensure strings are safe for built-in Latin-1 PDF fonts without crashing."""
    return str(text).encode("latin-1", errors="replace").decode("latin-1")


class ForensicPDF(FPDF):
    def header(self):
        self.set_fill_color(14, 19, 31)
        self.rect(0, 0, 210, 28, "F")
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(99, 102, 241)
        self.cell(
            0, 10,
            "POSETRUST MULTIMODAL DIGITAL FORENSIC REPORT",
            align="C", new_x="LMARGIN", new_y="NEXT",
        )
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(148, 163, 184)
        self.cell(
            0, 5,
            "Explainable Audio-Visual & Whole-Body Pose Video Authentication (KLCAP-2026-CYBER-05)",
            align="C", new_x="LMARGIN", new_y="NEXT",
        )
        self.ln(10)

    def footer(self):
        self.set_y(-18)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(148, 163, 184)
        self.cell(
            0, 5,
            f"Page {self.page_no()}/{{nb}} | PoseTrust Forensic System | KL University CSE Batch B-105",
            align="C", new_x="LMARGIN", new_y="NEXT",
        )
        self.cell(
            0, 4,
            "Disclaimer: Investigative indicator supporting human-led forensic review; not conclusive legal proof.",
            align="C",
        )


def _fmt_pct(val):
    if val is None:
        return "N/A"
    return f"{float(val) * 100:.2f}%"


def generate_pdf_report(results: dict, output_path: str = None) -> bytes:
    """Generate a complete multimodal PDF forensic report."""
    pdf = ForensicPDF()
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=20)

    # 1. Evidence & File Metadata
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 8, "1. EVIDENCE REGISTRATION & FILE METADATA", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(99, 102, 241)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    evidence_id = _pdf_safe(results.get("evidence_id", "PT-UNKNOWN"))
    file_name = _pdf_safe(results.get("file_name", "Unknown"))
    file_size = f"{results.get('file_size_mb', 0)} MB"
    media_type = _pdf_safe(str(results.get("media_type", "video")).upper())
    timestamp = _pdf_safe(str(results.get("analysis_timestamp", datetime.now(timezone.utc).isoformat()))[:19])
    file_hash = _pdf_safe(results.get("file_hash", "N/A"))
    dup_status = "DUPLICATE SUBMISSION" if results.get("is_duplicate") else "NEW EVIDENCE"

    metadata_rows = [
        ("Evidence ID:", evidence_id),
        ("Evidence Filename:", file_name),
        ("Media Type & Size:", f"{media_type} ({file_size})"),
        ("Duplicate Check:", dup_status),
        ("Analysis Timestamp (UTC):", timestamp),
        ("SHA-256 Input Hash:", file_hash),
    ]

    for label, val in metadata_rows:
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(51, 65, 85)
        pdf.cell(52, 6, label)
        pdf.set_font("Courier" if "Hash" in label or "ID" in label else "Helvetica", "", 8 if "Hash" in label else 9)
        pdf.multi_cell(138, 6, val, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(5)

    # 2. Investigation Outcome
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 8, "2. MULTIMODAL INVESTIGATION OUTCOME", new_x="LMARGIN", new_y="NEXT")
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    outcome = str(results.get("outcome", "Insufficient Evidence"))
    fake_prob = float(results.get("overall_fake_probability", 0.0))
    confidence = float(results.get("confidence", 0.0)) * 100

    if outcome == "Potential Manipulation":
        bg_color, text_color = (254, 226, 226), (185, 28, 28)
    elif outcome == "No Strong Indication":
        bg_color, text_color = (220, 252, 231), (21, 128, 61)
    else:
        bg_color, text_color = (254, 243, 199), (180, 83, 9)

    pdf.set_fill_color(*bg_color)
    pdf.set_text_color(*text_color)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 11, f"OUTCOME: {outcome.upper()}", border=1, align="C", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(
        0, 6,
        f"Fused Manipulation Score: {fake_prob * 100:.2f}%  |  Confidence: {confidence:.2f}%  |  Processing Time: {results.get('analysis_time_seconds', 0):.2f}s",
        align="C", new_x="LMARGIN", new_y="NEXT",
    )
    pdf.ln(5)

    # 3. Modality Breakdown
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 8, "3. MODALITY-WISE FORENSIC BREAKDOWN", new_x="LMARGIN", new_y="NEXT")
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    mods = results.get("modality_scores", {})
    pose = results.get("pose_analysis", {})
    audio = results.get("audio_analysis", {})
    cov = pose.get("coverage") or {}

    rows = [
        ("Visual Combined Risk (EffNet + AI-Diff)", _fmt_pct(mods.get("visual"))),
        ("  - EfficientNet-B0 (Face-Swap)", _fmt_pct(mods.get("effnet_faceswap"))),
        ("  - AI-Image Diffusion Detector", _fmt_pct(mods.get("ai_diffusion"))),
        ("Spectral Stream (2D FFT, 312-dim)", _fmt_pct(mods.get("spectral"))),
        ("Whole-Body Pose Anomaly", _fmt_pct(mods.get("pose"))),
        ("Audio & Lip-Voice Sync Anomaly", _fmt_pct(mods.get("audio"))),
        ("  - Voice Clone (Wav2Vec2)", _fmt_pct(audio.get("voice_deepfake_score"))),
        ("  - Lip-Voice Sync Score", _fmt_pct(audio.get("lip_sync_score"))),
        ("Frames Analyzed / Suspicious", f"{results.get('frames_analyzed', 0)} / {results.get('fake_frame_count', 0)}"),
        ("Facial Instances Detected", str(results.get("faces_detected", 0))),
        ("Pose Backend & Keypoint Coverage", _pdf_safe(f"{pose.get('backend', 'N/A')} ({cov.get('coverage_percent', 'N/A')}%)")),
    ]

    for label, val in rows:
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(85, 6, label, border=1)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(105, 6, val, border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(6)

    # 4. Chain of Custody
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 8, "4. DIGITAL CHAIN OF CUSTODY (SHA-256)", new_x="LMARGIN", new_y="NEXT")
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    res_summary = {
        "evidence_id": evidence_id,
        "outcome": outcome,
        "overall_fake_probability": round(fake_prob, 4),
        "input_hash": file_hash,
        "timestamp": timestamp,
    }
    report_digest = results.get("report_hash") or hashlib.sha256(
        json.dumps(res_summary, sort_keys=True).encode()
    ).hexdigest()

    pdf.set_font("Courier", "B", 8)
    pdf.set_text_color(71, 85, 105)
    pdf.set_fill_color(241, 245, 249)
    pdf.cell(0, 6, f"Report Integrity Digest: {report_digest}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Primary Evidence SHA256: {file_hash}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    if output_path:
        pdf.output(output_path)

    return bytes(pdf.output())
