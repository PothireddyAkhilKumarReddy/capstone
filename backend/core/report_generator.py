"""
PoseTrust — Multi-Page Visual Forensic PDF Report Generator
Produces a complete digital forensics examination report with:
  - Page 1: Metadata, Outcome, Degraded-Mode Alerts, Modality & Quality Breakdown, SHA-256 Custody
  - Page 2: Embedded Frame-by-Frame Manipulation Timeline Chart & 3-Panel Grad-CAM Evidence
  - Page 3: 2D FFT Spectra, 3-Panel Whole-Body Pose Overlay & Explicit Limitations
"""

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
from fpdf import FPDF

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "storage" / "artifacts"


def _pdf_safe(text: str) -> str:
    """Sanitize strings for built-in Latin-1 PDF fonts without crashing."""
    return str(text).encode("latin-1", errors="replace").decode("latin-1")


def _artifact_url_to_path(url: Optional[str]) -> Optional[Path]:
    if not url or not str(url).startswith("/artifacts/"):
        return None
    rel = str(url).replace("/artifacts/", "", 1).lstrip("/\\")
    candidate = (ARTIFACTS_DIR / rel).resolve()
    try:
        candidate.relative_to(ARTIFACTS_DIR.resolve())
    except ValueError:
        return None
    return candidate if candidate.exists() else None


def _draw_fitted_image(pdf: FPDF, img_path: Path, x: float, y: float, box_w: float, box_h: float) -> None:
    """Draw an image strictly inside (box_w, box_h) preserving aspect ratio so nothing ever overlaps."""
    img = cv2.imread(str(img_path))
    if img is None or img.size == 0:
        return
    ih, iw = img.shape[:2]
    scale = min(box_w / max(iw, 1), box_h / max(ih, 1))
    dw = iw * scale
    dh = ih * scale
    dx = x + (box_w - dw) / 2.0
    dy = y + (box_h - dh) / 2.0
    pdf.image(str(img_path), x=dx, y=dy, w=dw, h=dh)


def _render_timeline_png(scores, timestamps, out_path: Path) -> bool:
    """Render a crisp frame-by-frame timeline chart using OpenCV (no heavy matplotlib overhead)."""
    if not scores:
        return False
    w, h = 900, 260
    pad_l, pad_r, pad_t, pad_b = 52, 20, 28, 36
    img = np.full((h, w, 3), (248, 250, 252), dtype=np.uint8)

    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    # Grid & axes
    for pct in (0, 25, 50, 75, 100):
        y = pad_t + int(ph * (1.0 - pct / 100.0))
        if pct == 50:
            for dx in range(pad_l, w - pad_r, 12):
                cv2.line(img, (dx, y), (min(dx + 7, w - pad_r), y), (80, 80, 220), 1)
        else:
            cv2.line(img, (pad_l, y), (w - pad_r, y), (218, 226, 236), 1)
        cv2.putText(img, f"{pct}%", (8, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (71, 85, 105), 1, cv2.LINE_AA)

    cv2.rectangle(img, (pad_l, pad_t), (w - pad_r, pad_t + ph), (203, 213, 225), 1)
    cv2.putText(
        img,
        "Frame-by-Frame Manipulation Probability (Red dashed line = 50% threshold)",
        (pad_l, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (15, 23, 42),
        1,
        cv2.LINE_AA,
    )

    n = len(scores)
    pts = []
    for i, s in enumerate(scores):
        x = pad_l + int((i / max(n - 1, 1)) * pw) if n > 1 else pad_l + pw // 2
        y = pad_t + int((1.0 - max(0.0, min(1.0, float(s)))) * ph)
        pts.append((x, y))

    if len(pts) > 1:
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, (229, 70, 79), 2, cv2.LINE_AA)  # BGR indigo
    for (x, y), s in zip(pts[:: max(1, n // 45)], scores[:: max(1, n // 45)]):
        dot_c = (68, 68, 239) if float(s) >= 0.5 else (129, 185, 16)
        cv2.circle(img, (x, y), 3, dot_c, -1, cv2.LINE_AA)

    if n == 1:
        lbl = f"{timestamps[0]}s" if timestamps else "F1"
        (lw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.putText(img, lbl, (pad_l + pw // 2 - lw // 2, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (71, 85, 105), 1, cv2.LINE_AA)
    else:
        first_lbl = f"{timestamps[0]}s" if timestamps else "F1"
        last_lbl = f"{timestamps[-1]}s" if timestamps else f"F{n}"
        cv2.putText(img, first_lbl, (pad_l, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (71, 85, 105), 1, cv2.LINE_AA)
        (lw, _), _ = cv2.getTextSize(last_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.putText(img, last_lbl, (w - pad_r - lw, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (71, 85, 105), 1, cv2.LINE_AA)
    return bool(cv2.imwrite(str(out_path), img))


class ForensicPDF(FPDF):
    def header(self):
        self.set_fill_color(14, 19, 31)
        self.rect(0, 0, 210, 26, "F")
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(129, 140, 248)
        self.cell(
            0, 9,
            "POSETRUST MULTIMODAL DIGITAL FORENSIC REPORT",
            align="C", new_x="LMARGIN", new_y="NEXT",
        )
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(148, 163, 184)
        self.cell(
            0, 5,
            "Explainable Audio-Visual & Whole-Body Pose Video Authentication (KLCAP-2026-CYBER-05)",
            align="C", new_x="LMARGIN", new_y="NEXT",
        )
        self.ln(8)

    def footer(self):
        self.set_y(-16)
        self.set_font("Helvetica", "I", 7.5)
        self.set_text_color(100, 116, 139)
        self.cell(
            0, 4,
            f"Page {self.page_no()}/{{nb}} | PoseTrust v2.2 | KL University CSE Batch B-105 | CYBER-05",
            align="C", new_x="LMARGIN", new_y="NEXT",
        )
        self.cell(
            0, 4,
            "Disclaimer: Investigative indicator for human-led forensic review; not conclusive legal proof.",
            align="C",
        )

    def section_title(self, text: str):
        self.set_font("Helvetica", "B", 10.5)
        self.set_text_color(30, 41, 59)
        self.cell(0, 7, _pdf_safe(text), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(79, 70, 229)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(2.5)


def _fmt_pct(val):
    if val is None:
        return "N/A"
    return f"{float(val) * 100:.2f}%"


def generate_pdf_report(results: dict, output_path: str = None) -> bytes:
    """Generate a multi-page visual forensic PDF report."""
    pdf = ForensicPDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=18)

    # ── Page 1: Summary, Quality & Custody ───────────────────────────────────
    pdf.add_page()
    pdf.section_title("1. EVIDENCE REGISTRATION & FILE METADATA")

    evidence_id = _pdf_safe(results.get("evidence_id", "PT-UNKNOWN"))
    file_name = _pdf_safe(results.get("file_name", "Unknown"))
    file_size = f"{results.get('file_size_mb', 0)} MB"
    media_type = _pdf_safe(str(results.get("media_type", "video")).upper())
    timestamp = _pdf_safe(str(results.get("analysis_timestamp", datetime.now(timezone.utc).isoformat()))[:19])
    file_hash = _pdf_safe(results.get("file_hash", "N/A"))
    dup_status = "DUPLICATE SUBMISSION" if results.get("is_duplicate") else "NEW EVIDENCE"

    for label, val in [
        ("Evidence ID:", evidence_id),
        ("Evidence Filename:", file_name),
        ("Media Type & Size:", f"{media_type} ({file_size})"),
        ("Duplicate Check:", dup_status),
        ("Analysis Timestamp (UTC):", timestamp),
        ("SHA-256 Input Hash:", file_hash),
    ]:
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_text_color(51, 65, 85)
        pdf.cell(52, 5.5, label)
        pdf.set_font("Courier" if "Hash" in label or "ID" in label else "Helvetica", "", 7.5 if "Hash" in label else 8.5)
        pdf.multi_cell(138, 5.5, val, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(3)
    pdf.section_title("2. MULTIMODAL INVESTIGATION OUTCOME")

    outcome = _pdf_safe(results.get("outcome", "Insufficient Evidence"))
    fake_prob = float(results.get("overall_fake_probability", 0.0))
    confidence = float(results.get("confidence", 0.0)) * 100
    degraded = bool(results.get("degraded_mode", False))
    degraded_reasons = results.get("degraded_reasons") or []

    if outcome == "Potential Manipulation":
        bg_color, text_color = (254, 226, 226), (185, 28, 28)
    elif outcome == "No Strong Indication":
        bg_color, text_color = (220, 252, 231), (21, 128, 61)
    else:
        bg_color, text_color = (254, 243, 199), (180, 83, 9)

    pdf.set_fill_color(*bg_color)
    pdf.set_text_color(*text_color)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, f"OUTCOME: {outcome.upper()}", border=1, align="C", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.5)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(
        0, 5.5,
        f"Fused Score: {fake_prob * 100:.2f}%  |  Confidence: {confidence:.2f}%  |  Processing Time: {results.get('analysis_time_seconds', 0):.2f}s",
        align="C", new_x="LMARGIN", new_y="NEXT",
    )

    if degraded or degraded_reasons:
        pdf.ln(2)
        pdf.set_fill_color(255, 251, 235)
        pdf.set_text_color(146, 64, 14)
        pdf.set_font("Helvetica", "B", 8.2)
        warn_text = "DEGRADED / SAFE-MODE WARNING: " + "; ".join(
            _pdf_safe(str(r).strip().rstrip(".")) for r in degraded_reasons if str(r).strip()
        ) + "."
        pdf.multi_cell(0, 5, warn_text, border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(3)
    pdf.section_title("3. MODALITY-WISE FORENSIC BREAKDOWN")
    mods = results.get("modality_scores", {})
    pose = results.get("pose_analysis", {})
    audio = results.get("audio_analysis", {})
    q = results.get("quality_metrics", {})
    cov = pose.get("coverage") or {}

    cov_pct = cov.get("coverage_percent")
    cov_str = f"{cov_pct}%" if cov_pct is not None else "N/A"
    face_cov = q.get("face_coverage_pct")
    face_cov_str = f"{face_cov}%" if face_cov is not None else "N/A"

    for label, val in [
        ("Visual Combined Risk (EffNet + AI-Gen)", _fmt_pct(mods.get("visual"))),
        ("  - EfficientNet-B0 (Face-Swap)", _fmt_pct(mods.get("effnet_faceswap"))),
        ("  - CommunityForensics ViT (AI-Gen)", _fmt_pct(mods.get("ai_diffusion"))),
        ("  - ViT-B/16 + FFT Trained Fusion", _fmt_pct(mods.get("vit_fft_fusion"))),
        ("Spectral Stream (2D FFT, 312-dim)", _fmt_pct(mods.get("spectral"))),
        ("Whole-Body Pose Anomaly", _fmt_pct(mods.get("pose"))),
        ("Audio & Lip-Voice Sync Anomaly", _fmt_pct(mods.get("audio"))),
        ("  - Voice Clone (Wav2Vec2)", _fmt_pct(audio.get("voice_deepfake_score"))),
        ("  - Lip-Voice Sync Score", _fmt_pct(audio.get("lip_sync_score"))),
        ("Frames Analyzed / Suspicious", f"{results.get('frames_analyzed', 0)} / {results.get('fake_frame_count', 0)}"),
        ("Face Detector & Coverage", _pdf_safe(f"{(results.get('models_used') or {}).get('face_detector', 'N/A')} ({face_cov_str})")),
        ("Pose Backend & Keypoint Coverage", _pdf_safe(f"{pose.get('backend', 'N/A')} ({cov_str})")),
    ]:
        pdf.set_font("Helvetica", "B", 8.3)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(85, 5.4, _pdf_safe(label), border=1)
        pdf.set_font("Helvetica", "", 8.3)
        pdf.cell(105, 5.4, _pdf_safe(val), border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(3)
    pdf.section_title("4. FRAME QUALITY CHECKS & CHAIN OF CUSTODY (SHA-256)")
    pdf.set_font("Helvetica", "", 8.3)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(
        0, 5.5,
        f"Mean Sharpness (Laplacian): {q.get('mean_sharpness', 'N/A')}  |  Low-Res: {q.get('low_res_frames', 0)}  |  "
        f"Blurry: {q.get('blurry_frames', 0)}  |  Multi-Face: {q.get('multi_face_frames', 0)}  |  No-Face: {q.get('no_face_frames', 0)}",
        border=1, new_x="LMARGIN", new_y="NEXT",
    )
    res_summary = {
        "evidence_id": evidence_id,
        "outcome": outcome,
        "overall_fake_probability": round(fake_prob, 4),
        "input_hash": file_hash,
        "timestamp": timestamp,
    }
    report_digest = _pdf_safe(
        results.get("report_hash") or hashlib.sha256(json.dumps(res_summary, sort_keys=True).encode()).hexdigest()
    )
    pdf.ln(1.5)
    pdf.set_font("Courier", "B", 7.3)
    pdf.set_fill_color(241, 245, 249)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(0, 5.5, f"Report Integrity Digest: {report_digest}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5.5, f"Primary Evidence SHA256: {file_hash}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    # ── Page 2: Timeline & 3-Panel Grad-CAM Visual Evidence ──────────────────
    faces = results.get("face_artifacts") or []
    heatmaps = results.get("heatmap_artifacts") or []
    frame_scores = results.get("frame_scores") or []
    frame_timestamps = results.get("frame_timestamps") or []

    if frame_scores or faces:
        pdf.add_page()
        pdf.section_title("5. FRAME-BY-FRAME MANIPULATION TIMELINE")
        if frame_scores:
            with tempfile.TemporaryDirectory() as td:
                tl_path = Path(td) / "timeline.png"
                if _render_timeline_png(frame_scores, frame_timestamps, tl_path):
                    _draw_fitted_image(pdf, tl_path, 10, pdf.get_y(), 190, 50)
                    pdf.set_y(pdf.get_y() + 53)

        pdf.section_title("6. VISUAL CROPS & 3-PANEL GRAD-CAM ATTRIBUTION (CLASS 1: MANIPULATION)")
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(0, 4.5, "Warm regions indicate stronger positive influence on the Manipulation logit - not confirmed forged pixels.", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.5)

        for idx in range(min(3, len(faces))):
            f_item = faces[idx]
            hm_item = heatmaps[idx] if idx < len(heatmaps) else {}
            fp = _artifact_url_to_path(f_item.get("url"))
            rp = _artifact_url_to_path(hm_item.get("raw_url"))
            op = _artifact_url_to_path(hm_item.get("url"))
            img_w = 42
            img_h = 42
            if pdf.get_y() + img_h + 11 > 272:
                pdf.add_page()
            pdf.set_font("Helvetica", "B", 8)
            pdf.set_text_color(30, 41, 59)
            pdf.cell(0, 4.6, f"Frame {f_item.get('frame_idx', idx + 1)}  -  EffNet Score: {_fmt_pct(f_item.get('score'))}", new_x="LMARGIN", new_y="NEXT")
            y_img = pdf.get_y()
            if fp:
                _draw_fitted_image(pdf, fp, 16, y_img, img_w, img_h)
            if rp:
                _draw_fitted_image(pdf, rp, 84, y_img, img_w, img_h)
            if op:
                _draw_fitted_image(pdf, op, 152, y_img, img_w, img_h)
            pdf.set_y(y_img + img_h + 1)
            pdf.set_font("Helvetica", "", 7.5)
            pdf.set_text_color(100, 116, 139)
            pdf.set_x(16); pdf.cell(42, 4, "Original Face Crop", align="C")
            pdf.set_x(84); pdf.cell(42, 4, "Raw Activation Map", align="C")
            pdf.set_x(152); pdf.cell(42, 4, "Grad-CAM Overlay", align="C", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)

    # ── Page 3: 2D FFT, 3-Panel Pose, Spectrogram & Limitations ──────────────
    fft_arts = (results.get("fft_analysis") or {}).get("artifacts") or []
    pose_orig = _artifact_url_to_path(pose.get("orig_url"))
    pose_over = _artifact_url_to_path(pose.get("overlay_url"))
    pose_skel = _artifact_url_to_path(pose.get("skeleton_url"))
    audio_spec = _artifact_url_to_path((results.get("audio_analysis") or {}).get("spectrogram_url"))

    pdf.add_page()
    pdf.section_title("7. 2D FFT FREQUENCY-DOMAIN SPECTRA (128x128 HANN, 312-DIM)")
    if fft_arts:
        y_fft = pdf.get_y()
        fft_h = 42 if audio_spec else 48
        for idx, fa in enumerate(fft_arts[:3]):
            ap = _artifact_url_to_path(fa.get("url"))
            if ap:
                _draw_fitted_image(pdf, ap, 12 + idx * 66, y_fft, 54, fft_h)
        pdf.set_y(y_fft + fft_h + 1.2)
        pdf.set_font("Helvetica", "", 7.5)
        pdf.set_text_color(100, 116, 139)
        for idx, fa in enumerate(fft_arts[:3]):
            pdf.set_x(12 + idx * 66)
            pdf.cell(54, 4, f"Frame {fa.get('frame_idx')} ({_fmt_pct(fa.get('spectral_anomaly_score'))})", align="C")
        pdf.set_y(pdf.get_y() + (6 if audio_spec else 8))
    else:
        pdf.set_font("Helvetica", "I", 8.5)
        pdf.cell(0, 6, "No FFT spectrum artifacts were generated for this submission.", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    pdf.section_title("8. WHOLE-BODY POSE GEOMETRY (RTMW 133-KEYPOINT, 3-PANEL)")
    if pose_orig or pose_over or pose_skel:
        y_p = pdf.get_y()
        pose_h = 45 if audio_spec else 54
        if pose_orig:
            _draw_fitted_image(pdf, pose_orig, 10, y_p, 60, pose_h)
        if pose_over:
            _draw_fitted_image(pdf, pose_over, 75, y_p, 60, pose_h)
        if pose_skel:
            _draw_fitted_image(pdf, pose_skel, 140, y_p, 60, pose_h)
        pdf.set_y(y_p + pose_h + 1.2)
        pdf.set_font("Helvetica", "", 7.5)
        pdf.set_text_color(100, 116, 139)
        pdf.set_x(10); pdf.cell(60, 4, f"Original Frame {pose.get('frame_idx', '')}", align="C")
        pdf.set_x(75); pdf.cell(60, 4, "Skeleton Overlay", align="C")
        pdf.set_x(140); pdf.cell(60, 4, "Skeleton Representation", align="C", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3 if audio_spec else 5)
    else:
        pdf.set_font("Helvetica", "I", 8.5)
        pdf.cell(0, 6, "No whole-body pose overlay was generated (insufficient landmarks >= 0.4).", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    if audio_spec:
        if pdf.get_y() + 38 > 272:
            pdf.add_page()
        pdf.section_title("9. AUDIO MEL-SPECTROGRAM (64-BAND, 0-8 kHz)")
        y_sp = pdf.get_y()
        _draw_fitted_image(pdf, audio_spec, 10, y_sp, 190, 28)
        pdf.set_y(y_sp + 30)
        pdf.ln(2)
        lim_num = "10"
    else:
        lim_num = "9"

    if pdf.get_y() + 42 > 276:
        pdf.add_page()
    pdf.section_title(f"{lim_num}. LIMITATIONS, UNCERTAINTY & ETHICAL BOUNDARY")
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(51, 65, 85)
    limitations = [
        "- SHA-256 proves byte-level file integrity after intake; it does NOT establish authenticity of the original recording.",
        "- Heavy compression, low resolution (<180px), and motion blur can degrade deepfake classifiers and FFT spectra (NT-2).",
        "- Temporal pose dynamics and heuristic fusion are investigative indicators pending full multi-dataset calibration.",
        "- Cross-dataset generalisation to unseen manipulation methods (O3) must be interpreted alongside uncertainty flags.",
        "- Grad-CAM heatmaps show relative gradient sensitivity on the Manipulation logit, not calibrated pixel forgery masks.",
        "- Always combine PoseTrust reports with human expert forensic review before making legal or consequential decisions.",
    ]
    for line in limitations:
        pdf.multi_cell(0, 5, line, new_x="LMARGIN", new_y="NEXT")

    if output_path:
        pdf.output(output_path)

    return bytes(pdf.output())
