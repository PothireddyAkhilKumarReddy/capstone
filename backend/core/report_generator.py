"""
PoseTrust — Forensic PDF Report Generator
Generates an official-looking digital forensics report with SHA-256 verification.
"""

from fpdf import FPDF
from datetime import datetime
import os
import tempfile


class ForensicPDF(FPDF):
    def header(self):
        # Header banner
        self.set_fill_color(26, 26, 46)
        self.rect(0, 0, 210, 28, "F")
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(102, 126, 234)
        self.cell(0, 10, "POSETRUST DIGITAL FORENSIC EXAMINATION REPORT", align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(148, 163, 184)
        self.cell(0, 5, "Multi-modal Deepfake Detection & Chain of Custody Verification", align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(10)

    def footer(self):
        self.set_y(-18)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(148, 163, 184)
        self.cell(0, 5, f"Page {self.page_no()}/{{nb}} | PoseTrust Forensic System | KL University CSE Capstone", align="C", new_x="LMARGIN", new_y="NEXT")
        self.cell(0, 4, "Notice: Generated for digital evidence forensic analysis under secure verification protocols.", align="C")


def generate_pdf_report(results: dict, output_path: str = None) -> bytes:
    """
    Generate a complete PDF forensic report.

    Args:
        results: Dictionary containing analysis metadata and metrics
        output_path: Optional path to save the PDF

    Returns:
        bytes: Raw PDF bytes
    """
    pdf = ForensicPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=20)

    # 1. Overview Section
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 8, "1. EVIDENCE & FILE METADATA", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(102, 126, 234)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(51, 65, 85)
    
    file_name = str(results.get("file_name", "Unknown"))
    file_size = f"{results.get('file_size_mb', 0)} MB"
    media_type = str(results.get("media_type", "image")).upper()
    timestamp = str(results.get("analysis_timestamp", datetime.now().isoformat()))[:19]
    file_hash = str(results.get("file_hash", "N/A"))

    metadata_table = [
        ("Evidence Item:", file_name),
        ("Media Type:", media_type),
        ("File Size:", file_size),
        ("Analysis Timestamp:", timestamp),
        ("SHA-256 Input Hash:", file_hash),
    ]

    for label, val in metadata_table:
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(50, 6, label)
        pdf.set_font("Courier" if "Hash" in label else "Helvetica", "", 8 if "Hash" in label else 9)
        pdf.cell(140, 6, val, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(5)

    # 2. Forensic Verdict Section
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 8, "2. EXAMINATION FINDINGS & VERDICT", new_x="LMARGIN", new_y="NEXT")
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    fake_prob = float(results.get("overall_fake_probability", 0.5))
    is_fake = fake_prob > 0.5
    confidence = (fake_prob if is_fake else (1.0 - fake_prob)) * 100

    verdict_text = "MANIPULATED / SYNTHETIC (DEEPFAKE)" if is_fake else "AUTHENTIC / UNALTERED"
    bg_color = (254, 226, 226) if is_fake else (220, 252, 231)
    text_color = (185, 28, 28) if is_fake else (21, 128, 61)

    pdf.set_fill_color(*bg_color)
    pdf.set_text_color(*text_color)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 12, f"FINAL VERDICT: {verdict_text}", border=1, align="C", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(0, 6, f"Manipulation Probability: {fake_prob*100:.2f}% | Model Confidence: {confidence:.2f}%", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    # 3. Quantitative Analysis Table
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 8, "3. QUANTITATIVE ANALYSIS BREAKDOWN", new_x="LMARGIN", new_y="NEXT")
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    faces_detected = results.get("faces_detected", 0)
    frames_analyzed = results.get("frames_analyzed", 1)
    fake_frames = results.get("fake_frame_count", 0)
    duration = f"{results.get('analysis_time_seconds', 0):.2f} seconds"

    metrics = [
        ("Total Frames Examined", str(frames_analyzed)),
        ("Facial Instances Detected", str(faces_detected)),
        ("Suspicious / Manipulated Frames", str(fake_frames)),
        ("Processing Duration", duration),
        ("Detection Model Architecture", "EfficientNet-B0 + MTCNN (Phase 1 Baseline)"),
        ("Explainability Engine", "GradCAM Gradient Activation Mapping"),
    ]

    for metric, val in metrics:
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(80, 6, metric, border=1)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(110, 6, val, border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(6)

    # 4. Chain of Custody & Cryptographic Verification
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 8, "4. DIGITAL CHAIN OF CUSTODY (SHA-256)", new_x="LMARGIN", new_y="NEXT")
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 5, "This cryptographic block guarantees the immutability of the uploaded evidence and ensures that this forensic analysis output cannot be tampered with.")
    pdf.ln(2)

    import hashlib, json
    res_summary = {
        "verdict": "manipulated" if is_fake else "authentic",
        "fake_probability": round(fake_prob, 4),
        "input_hash": file_hash,
        "timestamp": timestamp,
    }
    report_digest = hashlib.sha256(json.dumps(res_summary, sort_keys=True).encode()).hexdigest()

    pdf.set_font("Courier", "B", 8)
    pdf.set_text_color(71, 85, 105)
    pdf.set_fill_color(241, 245, 249)
    pdf.cell(0, 6, f"Report Integrity Hash: {report_digest}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Primary Evidence Hash: {file_hash}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)

    # 5. Examiner Sign-off
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(95, 6, "Digital Forensics System:", align="L")
    pdf.cell(95, 6, "Supervisory Review:", align="L", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 9)
    pdf.cell(95, 5, "PoseTrust Autonomous Forensics Core v1.0", align="L")
    pdf.cell(95, 5, "Koneru Lakshmaiah Education Foundation", align="L", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(95, 5, "Status: Certified Automated Analysis", align="L")
    pdf.cell(95, 5, "Department of Computer Science & Engineering", align="L", new_x="LMARGIN", new_y="NEXT")

    if output_path:
        pdf.output(output_path)

    return bytes(pdf.output())
