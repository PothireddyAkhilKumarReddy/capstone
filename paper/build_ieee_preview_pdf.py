"""
Compile an immediately readable, IEEE-style double-column US-Letter preview PDF
using fpdf2 + matplotlib figures + verified references, AND zip the Overleaf LaTeX bundle.
"""
import zipfile
from pathlib import Path
from fpdf import FPDF
from PIL import Image

PAPER_DIR = Path(r"c:\Users\akhil\OneDrive\Documents\capstone\paper")
FIG_DIR = PAPER_DIR / "figures"

# US Letter: 215.9 x 279.4 mm (IEEE conference standard)
PW, PH = 215.9, 279.4
LM, RM, TM, BM = 15.8, 15.8, 19.0, 19.0
CONTENT_W = PW - LM - RM
GUTTER = 6.3
COL_W = (CONTENT_W - GUTTER) / 2.0


class IEEEPdf(FPDF):
    def __init__(self):
        super().__init__(orientation="P", unit="mm", format="Letter")
        self.set_margins(LM, TM, RM)
        self.set_auto_page_break(False)
        self.col = 0
        self.col_top = TM
        self.in_cols = False

    def footer(self):
        self.set_y(-11)
        self.set_font("Times", "", 8)
        self.set_text_color(70, 70, 70)
        self.cell(0, 5, f"{self.page_no()}", align="C")

    def col_x(self, col=None):
        c = self.col if col is None else col
        return LM + c * (COL_W + GUTTER)

    def start_cols(self, y=None):
        self.in_cols = True
        self.col = 0
        self.col_top = self.get_y() if y is None else y
        self.set_xy(self.col_x(0), self.col_top)

    def check_space(self, needed_h):
        if self.get_y() + needed_h > PH - BM:
            if self.col == 0:
                self.col = 1
                self.set_xy(self.col_x(1), self.col_top)
            else:
                self.add_page()
                self.col = 0
                self.col_top = TM
                self.set_xy(self.col_x(0), self.col_top)

    def write_col_text(self, text, style="", size=9.2, lh=3.95, align="J", space_after=1.4, italic=False, bold=False):
        if bold and italic:
            st = "BI"
        elif bold:
            st = "B"
        elif italic:
            st = "I"
        else:
            st = style
        self.set_font("Times", st, size)
        self.set_text_color(15, 15, 15)
        lines = self.multi_cell(COL_W, lh, text, dry_run=True, output="LINES")
        if self.get_y() + len(lines) * lh + 0.5 <= PH - BM:
            self.set_x(self.col_x())
            self.multi_cell(COL_W, lh, text, align=align)
            self.set_y(self.get_y() + space_after)
            return
        for ln in lines:
            self.check_space(lh + 0.5)
            self.set_x(self.col_x())
            self.cell(COL_W, lh, ln, align="L", new_x="LMARGIN", new_y="NEXT")
        self.set_y(self.get_y() + space_after)

    def section_heading(self, text):
        self.check_space(10)
        self.set_y(self.get_y() + 2.2)
        self.set_font("Times", "B", 9.6)
        self.set_text_color(10, 10, 10)
        self.set_x(self.col_x())
        self.cell(COL_W, 4.6, text.upper(), align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(140, 140, 140)
        y_l = self.get_y()
        self.line(self.col_x() + 14, y_l, self.col_x() + COL_W - 14, y_l)
        self.set_y(y_l + 1.4)

    def sub_heading(self, text):
        self.check_space(26)
        self.set_y(self.get_y() + 1.2)
        self.set_font("Times", "I", 9.2)
        self.set_text_color(20, 20, 20)
        self.set_x(self.col_x())
        self.cell(COL_W, 4.2, text, align="L", new_x="LMARGIN", new_y="NEXT")
        self.set_y(self.get_y() + 0.6)

    def add_col_figure(self, img_path: Path, caption: str, max_h=62):
        with Image.open(img_path) as im:
            iw, ih = im.size
        w = COL_W
        h = w * (ih / iw)
        if h > max_h:
            h = max_h
            w = h * (iw / ih)
        cap_lines = self._count_lines(caption, 7.6, 3.1, COL_W)
        total_h = h + 2.5 + cap_lines * 3.1 + 2.5
        self.check_space(total_h)
        y0 = self.get_y()
        dx = self.col_x() + (COL_W - w) / 2.0
        self.image(str(img_path), x=dx, y=y0, w=w, h=h)
        self.set_xy(self.col_x(), y0 + h + 1.5)
        self.set_font("Times", "", 7.6)
        self.set_text_color(45, 45, 45)
        self.multi_cell(COL_W, 3.1, caption, align="J")
        self.set_y(self.get_y() + 2.4)

    def _count_lines(self, text, size, lh, w):
        self.set_font("Times", "", size)
        return len(self.multi_cell(w, lh, text, dry_run=True, output="LINES"))

    def add_wide_figure(self, img_path: Path, caption: str, width_mm=None, max_h=78):
        """Place a full-width IEEE figure* cleanly across the top of a new page."""
        if self.in_cols and (self.col > 0 or self.get_y() > self.col_top + 0.5):
            self.add_page()
        with Image.open(img_path) as im:
            iw, ih = im.size
        w = width_mm or CONTENT_W
        h = w * (ih / iw)
        if h > max_h:
            h = max_h
            w = h * (iw / ih)
        dx = LM + (CONTENT_W - w) / 2.0
        y0 = TM
        self.image(str(img_path), x=dx, y=y0, w=w, h=h)
        self.set_xy(LM, y0 + h + 1.5)
        self.set_font("Times", "", 7.8)
        self.set_text_color(40, 40, 40)
        self.multi_cell(CONTENT_W, 3.2, caption, align="C")
        self.col = 0
        self.col_top = self.get_y() + 3.5
        self.set_xy(self.col_x(0), self.col_top)

    def add_table(self, title: str, headers, rows, col_widths, aligns=None):
        aligns = aligns or (["L"] + ["C"] * (len(headers) - 1))
        row_h = 3.25
        est_h = 8 + (len(rows) + 1) * row_h + 3
        self.check_space(est_h)
        self.set_font("Times", "B", 7.8)
        self.set_text_color(15, 15, 15)
        self.set_x(self.col_x())
        self.multi_cell(COL_W, 3.3, title, align="C")
        self.set_y(self.get_y() + 0.8)

        x0 = self.col_x()
        y = self.get_y()
        self.set_draw_color(20, 20, 20)
        self.set_line_width(0.35)
        self.line(x0, y, x0 + sum(col_widths), y)
        y += 0.6
        self.set_font("Times", "B", 7.3)
        cx = x0
        for htxt, cw, al in zip(headers, col_widths, aligns):
            self.set_xy(cx, y)
            self.cell(cw, row_h, htxt, align=al)
            cx += cw
        y += row_h + 0.3
        self.set_line_width(0.22)
        self.line(x0, y, x0 + sum(col_widths), y)
        y += 0.5
        self.set_font("Times", "", 7.1)
        for r in rows:
            cx = x0
            for val, cw, al in zip(r, col_widths, aligns):
                self.set_xy(cx, y)
                self.cell(cw, row_h, str(val), align=al)
                cx += cw
            y += row_h
        self.set_line_width(0.35)
        self.line(x0, y + 0.3, x0 + sum(col_widths), y + 0.3)
        self.set_y(y + 2.8)


def safe(s: str) -> str:
    return s.encode("latin-1", errors="replace").decode("latin-1")


def build_pdf():
    pdf = IEEEPdf()
    pdf.add_page()

    # Title Block (Full width, IEEE style)
    pdf.set_font("Times", "B", 16.5)
    pdf.set_text_color(10, 10, 10)
    pdf.multi_cell(
        CONTENT_W, 6.5,
        safe("PoseTrust: Explainable Audio-Visual Deepfake Detection Using Whole-Body Pose Dynamics for Forensic Video Authentication"),
        align="C",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(2.0)
    pdf.set_font("Times", "", 9.4)
    pdf.set_x(LM)
    pdf.multi_cell(
        CONTENT_W, 4.2,
        safe("Anusha Papasani^1, Rajyalakshmi Kottapalli^1, Akella Lakshmi Ananya^1, Gangitla Mounika^1,\n"
             "Pothireddy Akhil Kumar Reddy^1, Muppidi Venkata Sai Reethika^1, and Sivarambabu Gogineni^2"),
        align="C",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_x(LM)
    pdf.set_font("Times", "I", 8.0)
    pdf.set_text_color(45, 45, 45)
    pdf.multi_cell(
        CONTENT_W, 3.6,
        safe("^1Dept. of CSE, Koneru Lakshmaiah Education Foundation, Green Fields, Vaddeswaram, Guntur, Andhra Pradesh, India\n"
             "^2Dept. of CSE, NRI Institute of Technology, Visadala, Medikonduru, Guntur, Andhra Pradesh 522438, India\n"
             "anushapapasani@kluniversity.in, rajyalakshmi.kottapalli@gmail.com, {2300030017, 2300032747, 2300031067, 2300032779}@kluniversity.in, sivaram687@gmail.com"),
        align="C",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3.2)
    pdf.set_draw_color(180, 180, 180)
    pdf.line(LM, pdf.get_y(), PW - RM, pdf.get_y())
    pdf.ln(2.6)

    pdf.start_cols()

    # Abstract & Index Terms
    pdf.write_col_text(
        safe("Abstract--Deepfake media generated by face-swapping, neural reenactment, text-to-speech cloning, and diffusion models "
             "increasingly threatens evidentiary integrity in digital forensics. While convolutional classifiers achieve strong in-distribution "
             "accuracy on curated benchmarks, single-backbone detectors degrade sharply under unseen manipulation methods, social-media "
             "re-encoding, and partial-modality inputs, often issuing overconfident yet unreliable verdicts. This paper presents PoseTrust (v2.2.0), "
             "an end-to-end, explainable, and fail-secure multimodal forensic video authentication framework designed for human-led investigation. "
             "PoseTrust integrates four parallel streams under a zero-skip sequential processor: (i) batched EfficientNet-B0 face-swap scoring paired "
             "with full-frame CommunityForensics ViT synthesis detection and 3-panel Grad-CAM attribution; (ii) 128x128 Hann-windowed 2D FFT "
             "spectral descriptors fused with frozen ViT-B/16 embeddings (1,080-d); (iii) RTMW 133-keypoint whole-body pose tracking with a "
             "shoulder-gated TemporalPoseBiGRU; and (iv) energy-gated Wav2Vec2 synthetic-speech detection combined with lag-swept 20-point "
             "mouth-aspect-ratio (MAR) lip-voice synchronization. Evidence intake and model artifacts are cryptographically pinned with SHA-256 "
             "checksums, while quality and disagreement guardrails enforce Inconclusive / Degraded Quality abstention (conf <= 0.45) on compromised "
             "inputs. After removing 10,263 overlapping images in Checkpoint I (65,381 -> 55,118), Checkpoint II evaluations across Celeb-DF v2, "
             "FaceForensics++ C23, and MAVOS-DD show 0.9981 clean O2 ROC-AUC (FNR 2.64%), 0.9866 ROC-AUC under 0.5x+JPEG q=40 compression, "
             "0.7908 for ViT+FFT, 0.7461 five-fold OOF for TemporalPoseBiGRU, and 0.7667 for calibrated multimodal fusion. Unseen-method O3 "
             "testing drops to 0.6216 ROC-AUC (FNR 96.48%), motivating multi-generator training and abstention. Automated checks pass 7/7 "
             "negative tests (0 unsafe verdicts; 30-trial recovery p95=32.0 ms) and 9/9 API contract tests."),
        size=8.2, lh=3.45, bold=False, space_after=1.6,
    )
    pdf.write_col_text(
        safe("Index Terms--Deepfake detection, multimodal forensics, explainable AI, whole-body pose dynamics, Grad-CAM, "
             "2D FFT, lip-voice synchronization, chain of custody, SHA-256."),
        size=8.0, lh=3.35, italic=True, space_after=2.0,
    )

    # I. Introduction
    pdf.section_heading("I. Introduction")
    pdf.write_col_text(safe(
        "Modern generative pipelines synthesize photorealistic face-swaps, diffusion portraits, cloned voices, and lip-sync edits on consumer "
        "hardware. Deploying deepfake detectors merely as binary Real/Fake oracles creates severe operational risk in forensic workflows: "
        "high-confidence false negatives on unseen generators erode trust, whereas false positives on compressed mobile media risk wrongful attribution."
    ))
    pdf.write_col_text(safe(
        "Three practical gaps separate benchmark classifiers from deployable forensic tools. First, dataset leakage and single-domain overfitting "
        "inflate in-distribution accuracy while masking sharp drops on unseen manipulation methods [1], [2]. Second, modality isolation prevents "
        "face-only classifiers from catching cloned speech [4], [5] or full-frame AI images [6], while naive imputation treats missing streams as benign. "
        "Third, operational custody and fail-secure behavior are rarely evaluated: systems seldom pin model weights, detect cross-stream disagreement, "
        "abstain under heavy compression, or recover deterministically from mid-job crashes."
    ))
    pdf.write_col_text(safe(
        "We present PoseTrust (v2.2.0), a modular multimodal forensic studio built around zero-skip frame inspection, human-interpretable attribution, "
        "and fail-secure safeguards. Our contributions are: (1) a zero-skip architecture unifying EfficientNet-B0, CommunityForensics ViT, 1,080-d "
        "ViT-B/16+2D FFT fusion, 133-keypoint RTMW+TemporalPoseBiGRU pose dynamics, and speech-gated Wav2Vec2+MAR lip-sync; (2) leakage-free CP-I "
        "audits, 2,000-resample group-bootstrap CIs, 0.5x+JPEG q=40 stress tests, and honest unseen-O3 reporting (0.6216 AUC, 96.48% FNR); "
        "(3) runtime modality gating, NT-1 disagreement flags, NT-2 degraded-quality abstention, and NT-4 SHA-256 weight pinning; and (4) a 6-page "
        "interactive web studio plus 3-page visual audit PDF validated by 7/7 negative tests and 9/9 API contract checks."
    ))

    # II. Related Work
    pdf.section_heading("II. Related Work")
    pdf.sub_heading("A. Deepfake Benchmarks and Generalization Limits")
    pdf.write_col_text(safe(
        "FaceForensics++ [1] standardized facial manipulation families across raw, c23, and c40 compression. Celeb-DF v2 [2] and DFDC [3] raised "
        "realism and diversity, while DeepfakeBench [23] unified preprocessing and cross-manipulation testing. Beyond visual-only fakes, "
        "FakeAVCeleb [4] paired face edits with cloned speech, AV-Deepfake1M [25] introduced LLM-driven audio-visual edits, and MAVOS-DD [5] "
        "provided multilingual open-set audio-video fakes. For still-image synthesis, Community Forensics [6] scaled training across 4,803 generators."
    ))
    pdf.sub_heading("B. Spatial, Spectral, Audio-Visual, and Pose Cues")
    pdf.write_col_text(safe(
        "EfficientNet [7], Vision Transformers [8], and Self-Blended Images (SBI) [22] advance spatial forgery detection, while Frank et al. [9] "
        "and Durall et al. [10] expose CNN upsampling artifacts in frequency space. SyncNet [18], LipForensics [19], and POI-AV [24] target "
        "audio-visual lip and speaker consistency; Wav2Vec 2.0 [17] and WavLM [28] enable synthetic speech detection (PoseTrust deploys Wav2Vec 2.0 "
        "for CPU efficiency). Early head-pose forensics [21] motivated structural tracking via MTCNN [13], YuNet [12], RTMPose [14], DWPose [27], "
        "and 133-keypoint RTMW [15], feeding GRU encoders [16] or graph models such as ST-GCN [26]."
    ))
    pdf.sub_heading("C. Explainability and Forensic Integrity")
    pdf.write_col_text(safe(
        "Grad-CAM [11] provides lightweight logit attribution alongside Integrated Gradients [29], though sensitivity maps are distinct from "
        "calibrated forgery masks. NIST FIPS 180-4 SHA-256 [20] guarantees post-intake byte integrity. Table I compares prior paradigms."
    ))

    # Wide Fig 1 on top of Page 2, followed cleanly by Table I + Section III
    pdf.add_wide_figure(
        FIG_DIR / "fig1_architecture.png",
        "Fig. 1. End-to-end PoseTrust (v2.2.0) multimodal forensic pipeline. Streaming intake computes SHA-256 digests and deduplicates submissions; "
        "startup integrity gates (NT-4/NT-5) verify all five pinned model artifacts beneath the parallel streams before gated calibrated fusion and reporting.",
        max_h=78,
    )

    pdf.add_table(
        "TABLE I. CAPABILITY COMPARISON AGAINST PRIOR PARADIGMS",
        ["Capability", "CNN", "FFT/ViT", "A/V", "Ours"],
        [
            ["Zero-skip full-frame scan", "Part.", "No", "Part.", "Yes"],
            ["Face-swap + AI-gen dual path", "No", "Yes", "No", "Yes"],
            ["2D FFT + ViT-B/16 fusion", "No", "Yes", "No", "Yes"],
            ["133-KP pose + BiGRU", "No", "No", "No", "Yes"],
            ["Speech clone + MAR lag sweep", "No", "No", "Yes", "Yes"],
            ["3-panel Grad-CAM / Pose XAI", "Part.", "No", "No", "Yes"],
            ["SHA-256 intake + weights", "No", "No", "No", "Yes"],
            ["NT-1..5 safe abstention", "No", "No", "No", "Yes"],
        ],
        [37.0, 12.0, 14.0, 11.5, 14.5],
    )

    # III. System Architecture & Methodology
    pdf.section_heading("III. System Architecture and Methodology")
    pdf.sub_heading("A. Intake, Zero-Skip Streaming, and Quality Gate")
    pdf.write_col_text(safe(
        "Uploads (500 MB cap, HTTP 413) stream in 1 MB chunks to compute FIPS 180-4 SHA-256 digests [20] and query SQLite for duplicates prior to "
        "inference. Videos default to zero-skip sequential streaming, inspecting 100% of frames without holding raw frame arrays in RAM. Faces are "
        "localized with YuNet (ONNX) [12] plus MTCNN [13] and Haar fallbacks, cropped with a 20% margin, and resized to 224x224 RGB. Sharpness is "
        "measured via Laplacian variance on the raw unresized face bounding box so smooth 1080p backgrounds do not trigger false blur flags. Inputs "
        "with min(W,H) < 180 px or Laplacian < 25.0 raise the NT-2 degraded-quality flag."
    ))
    pdf.sub_heading("B. Visual Forgery, AI Synthesis, and Grad-CAM")
    pdf.write_col_text(safe(
        "EfficientNet-B0 [7] (4.38M parameters, 16.83 MB, 362 tensors) scores face crops in batches of 32. In parallel, CommunityForensics ViT-Small "
        "[6] evaluates up to 4 unmodified full frames (min side >= 192 px) to detect latent-diffusion synthesis without crop-resampling artifacts. "
        "Grad-CAM [11] hooks conv_head targeting Class 1 (Manipulation) logit to export Original, Raw Activation Map, and Overlay panels."
    ))
    pdf.sub_heading("C. 2D FFT Spectral & ViT-B/16 Fusion (1,080-d)")
    pdf.write_col_text(safe(
        "Representative face crops (max 4/video) are grayscaled, resized to 128x128, mean-centered, multiplied by a 2D Hann window W_H, and transformed "
        "via shifted 2D FFT: S(u,v) = log(1 + |F_shift((I_g - mean) * W_H)(u,v)|). We extract 312 descriptors (32 radial bins, 12 angular sectors, "
        "4 band energies, 8 global moments, 16x16 pooled grid = 256) and concatenate frozen ViT-B/16 embeddings (768-d) [8] for scoring by a trained "
        "StandardScaler + LogisticRegression pipeline (vit_fft_fusion.joblib)."
    ))
    pdf.sub_heading("D. Whole-Body Pose Dynamics & Shoulder Gate")
    pdf.write_col_text(safe(
        "RTMW/RTMLib Lightweight [15], [14] extracts 133 keypoints (17 body, 6 foot, 68 face/lip, 42 hands) at ~5 FPS (confidence >= 0.4). A 2-layer "
        "bidirectional GRU (TemporalPoseBiGRU) [16] ingests up to T=60 frames of shoulder-centered, shoulder-width-scaled positions and velocities "
        "(68-d/frame). To prevent scale collapse on tight face-only crops, the BiGRU runs only when both shoulders are visible in >= 50% of sampled "
        "frames; otherwise, confidence-masked trajectory heuristics (jitter, frozen limbs, head-shoulder sync) are used."
    ))
    pdf.sub_heading("E. Audio Forensics & Lag-Swept Lip-Voice Sync")
    pdf.write_col_text(safe(
        "Tracks resampled to 16 kHz mono require modulated speech energy (RMS_max > 0.015 and P90 - P10 > 0.005) before invoking Wav2Vec 2.0 [17] "
        "(up to three 6 s chunks) or rendering a 64-band Mel-spectrogram. Twenty RTMW lip landmarks yield interpolated Mouth Aspect Ratio (MAR) "
        "opening+velocity signals cross-correlated with RMS energy across +/-250 ms lags (3 <= L <= 8 frames), penalizing only dubbing offsets > 150 ms. "
        "Combined audio risk uses 0.65 * p_voice + 0.35 * (1 - p_sync) when both signals exist."
    ))
    pdf.sub_heading("F. Calibrated Fusion & Fail-Secure Safe Mode")
    pdf.write_col_text(safe(
        "Base weighted fusion uses weights 0.48 (visual), 0.14 (ViT+FFT), 0.03 (spectral), 0.15 (pose), and 0.20 (audio), renormalized over active "
        "streams. The calibrated logistic-regression meta-classifier (multimodal_fusion.joblib) executes strictly when pose and audio are both present, "
        "avoiding zero-imputation bias on missing streams. Single-stream forensic triggers prevent dilution (visual >= 0.60, AI-gen >= 0.60, voice >= 0.70). "
        "EXIF/C2PA header scans provide supporting context only. NT-1 flags cross-stream disagreements >= 0.55; when fused risk < 0.50 on degraded "
        "inputs (NT-2/NT-4), PoseTrust outputs Inconclusive / Degraded Quality with confidence capped at <= 0.45."
    ))

    # IV. Experimental Setup
    pdf.section_heading("IV. Experimental Setup and Datasets")
    pdf.write_col_text(safe(
        "Experiments use fixed seed 42 across two checkpoints. Checkpoint I (CP-I) audited Celeb-DF Preprocessed (65,381 original images: 45,766 train, "
        "13,075 val, 6,540 test), removing 10,263 overlapping images to form a clean 55,118-image partition (38,588 train / 11,016 val / 5,514 test: "
        "4,042 Fake, 1,472 Real). Checkpoint II (CP-II v2.2.0, evidence_manifest.json) combines Celeb-DF v2 [2], FaceForensics++ C23 [1], and "
        "MAVOS-DD [5] talking-head videos: 40,000 train, 5,000 val, 5,000 clean O2 test, 5,000 unseen-method O3 FF++ test, and 240 multimodal videos. "
        "EfficientNet-B0 trained 12 epochs (0-11, pos_weight=1.0), peaking at epoch 10 (val_loss=0.0525, val_acc=98.20%, val_auc=0.9985). "
        "Stress testing applies 0.5x downscaling plus JPEG q=40 re-encoding; CP-I ablation uses 2,000 group-bootstrap resamples."
    ))

    # V. Results
    pdf.section_heading("V. Results and Robustness Analysis")
    pdf.sub_heading("A. CP-I Leakage Audit and Feature Ablation")
    pdf.add_col_figure(
        FIG_DIR / "fig2_cpi_leakage_and_models.png",
        "Fig. 2. Checkpoint I evaluation. (a) Removal of 10,263 overlapping images (65,381 -> 55,118). (b) Held-out accuracy and Macro F1 (n=5,514).",
    )
    pdf.add_table(
        "TABLE II. CP-I HELD-OUT TEST METRICS (n=5,514)",
        ["Model / Features", "Acc.", "P", "R", "F1", "AUC"],
        [
            ["EfficientNet-B0", "97.71", "97.34", "96.80", "97.06", "0.9962"],
            ["ViT+FFT (1,080-d)", "84.64", "80.35", "85.16", "81.95", "0.9242"],
            ["Frozen ViT (768-d)", "83.51", "79.26", "84.37", "80.82", "0.9187"],
            ["2D FFT Only (312-d)", "76.30", "71.17", "74.55", "72.17", "0.8092"],
        ],
        [31.0, 11.2, 11.2, 11.2, 11.2, 13.2],
    )
    pdf.write_col_text(safe(
        "EfficientNet-B0 classified 5,388/5,514 test images correctly (TP=3,992, FN=50, FP=76, TN=1,396). Compared against frozen ViT-B/16, 1,080-d "
        "ViT+FFT fusion fixed 205 errors and introduced 143 new errors (62 net fewer; Table III). Because all 95% group-bootstrap intervals cross "
        "zero, the gain is descriptive rather than conclusive on CP-I."
    ))
    pdf.add_table(
        "TABLE III. CP-I BOOTSTRAP ABLATION (ViT+FFT vs. ViT)",
        ["Metric", "Diff.", "95% Group-Bootstrap CI"],
        [
            ["Accuracy", "+1.12 pp", "[-0.37, +2.77] pp"],
            ["Macro F1", "+1.13 pp", "[-0.39, +2.72] pp"],
            ["ROC-AUC", "+0.0055", "[-0.0029, +0.0150]"],
        ],
        [24.0, 22.0, 43.0],
    )

    pdf.sub_heading("B. CP-II (v2.2.0) Robustness and Unseen-O3 Gap")
    pdf.add_col_figure(
        FIG_DIR / "fig3_cpii_robustness_and_errors.png",
        "Fig. 3. CP-II (v2.2.0) evaluation. (a) ROC-AUC across clean, compressed, multimodal, and unseen-O3 splits. (b) FPR vs. FNR asymmetry.",
        max_h=32,
    )
    pdf.add_table(
        "TABLE IV. CP-II (v2.2.0) BENCHMARK SUMMARY",
        ["Model / Split", "ROC-AUC", "FPR", "FNR"],
        [
            ["EffNet-B0 O2 Clean (n=5,000)", "0.9981", "1.76%", "2.64%"],
            ["EffNet-B0 0.5x + JPEG q=40", "0.9866", "2.16%", "12.44%"],
            ["EffNet-B0 O3 Unseen (n=5,000)", "0.6216", "1.60%", "96.48%"],
            ["ViT-B/16 + 2D FFT (1,080-d)", "0.7908", "--", "--"],
            ["TemporalPoseBiGRU (5-fold)", "0.7461", "--", "--"],
            ["Multimodal Fusion (MAVOS)", "0.7667", "--", "--"],
        ],
        [44.0, 15.0, 14.5, 15.5],
    )
    pdf.add_col_figure(
        FIG_DIR / "fig4_training_curves.png",
        "Fig. 4. CP-II EfficientNet-B0 loss and accuracy curves (epochs 0-11); best validation checkpoint saved at epoch 10 (val_auc=0.9985).",
        max_h=27,
    )
    pdf.write_col_text(safe(
        "EfficientNet-B0 maintains strong clean (0.9981) and compressed (0.9866) AUC, though FNR jumps 4.7x under 0.5x+q=40 degradation. On the "
        "unseen FF++ O3 method, AUC drops sharply to 0.6216 while FPR stays 1.60% and FNR spikes to 96.48%--the single backbone systematically "
        "defaults to 'Real' on novel fakes, confirming why abstention guardrails and multi-generator training are critical. ViT+FFT (0.7908), "
        "TemporalPoseBiGRU (0.7461), and calibrated multimodal fusion (0.7667) provide complementary non-RGB forensic evidence."
    ))

    # VI. Security & Qualitative
    pdf.section_heading("VI. Operational Security & Explainability")
    pdf.add_table(
        "TABLE V. AUTOMATED ACCEPTANCE & SECURITY CHECKS",
        ["Check", "Observed Outcome", "Status"],
        [
            ["NT-1 Disagreement", "Flags dual conflict (0.8337)", "PASS"],
            ["NT-2 Low-res/blur", "Safe mode, conf <= 0.45", "PASS"],
            ["NT-3 Re-encoding", "Degraded flagged (160px)", "PASS"],
            ["NT-4 Tamper guard", "SHA-256 mismatch->degraded", "PASS"],
            ["NT-5 Crash recovery", "Stale job -> failed", "PASS"],
            ["FR-4 Hash + PDF", "Deterministic digest + PDF", "PASS"],
            ["Manifest (5/5)", "All SHA-256 hashes match", "PASS"],
            ["KPI-4 unsafe/fail", "0 unsafe/failed verdicts", "PASS"],
            ["KPI-6 (30 trials)", "p50=31.0 p95=32.0 p99=42.65ms", "PASS"],
            ["O2 oracle fixture", "Passed (63.0 ms, 400x400)", "PASS"],
            ["API integration", "9/9 contract/400/404 tests", "PASS"],
        ],
        [29.0, 47.0, 13.0],
    )
    pdf.write_col_text(safe(
        "Auditing also resolved three subtle deployment defects: (i) a scikit-learn 1.6.1-to-1.9.1 SimpleImputer._fill_dtype compatibility shim "
        "preserving pinned .joblib SHA-256 hashes; (ii) silent-track spectrogram emission gated behind active speech energy; and (iii) tightened "
        "C2PA/JUMBF byte signature matching to avoid binary false positives."
    ))

    # Wide Fig 5 on top of next page (or clean flow)
    pdf.add_wide_figure(
        FIG_DIR / "fig5_qualitative_evidence.png",
        "Fig. 5. Qualitative 5-panel explainability output on degraded clip PT-5168D270-8669 (124x152 px, zero-skip 297 frames). Grad-CAM shows "
        "relative sensitivity on the Class 1 Manipulation logit (not pixel forgery masks); sub-180 px input triggers NT-2 abstention (conf. 45.0%).",
        max_h=45,
    )

    # VII. Limitations & Ethical Boundary
    pdf.section_heading("VII. Limitations and Ethical Boundary")
    pdf.write_col_text(safe(
        "PoseTrust explicitly documents five operational boundaries: (1) SHA-256 verifies post-intake byte integrity only, not original camera "
        "authenticity, and social apps routinely strip EXIF/C2PA tags; (2) single-backbone O3 FNR (96.48%) reveals vulnerability to unseen generators "
        "prior to multi-generator retraining; (3) Grad-CAM indicates relative logit sensitivity rather than calibrated pixel masks; (4) tight head-only "
        "crops disable TemporalPoseBiGRU and silent tracks disable speech forensics; (5) Celeb-DF v2, FF++ C23, and MAVOS-DD are used under "
        "academic non-commercial terms (illustrative face figures should cite licensed benchmark origin or anonymize unconsented faces before "
        "camera-ready); and (6) formal two-rater human evaluation under KPI-2 (target >= 80/100) remains pending. Outputs are investigative "
        "indicators for human-led review, never standalone legal proof."
    ))

    # VIII. Conclusion
    pdf.section_heading("VIII. Conclusion and Future Work")
    pdf.write_col_text(safe(
        "PoseTrust (v2.2.0) unifies zero-skip facial forgery detection, full-frame AI-synthesis screening, 1,080-d ViT-B/16+2D FFT fusion, "
        "shoulder-gated 133-keypoint whole-body pose dynamics, speech-gated Wav2Vec2 and MAR lip-sync, Grad-CAM attribution, SHA-256 intake/weight "
        "pinning, and fail-secure abstention. Experiments confirm 0.9981 clean and 0.9866 compressed ROC-AUC alongside 7/7 negative tests and 9/9 "
        "API contracts, while exposing the unseen-O3 FNR gap (96.48%). Immediate next steps include multi-generator v3.0 training (Celeb-DF v2, "
        "FF++ C23, video-grouped visual MAVOS-DD crops excluding audio-only fakes, cosine annealing, 0.05 label smoothing, C=0.2 ViT+FFT, and SBI "
        "[22]); evaluating FakeAVCeleb [4], AV-Deepfake1M [25], ST-GCN [26], DWPose [27], WavLM [28], cross-modal attention, and Integrated Gradients "
        "[29]; the two-rater KPI-2 study; and containerized public deployment."
    ))

    # References (IEEE numbered [1]-[20])
    pdf.section_heading("References")
    refs = [
        "[1] A. Rossler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, and M. Niessner, \"FaceForensics++: Learning to detect manipulated facial images,\" in Proc. IEEE/CVF ICCV, 2019, pp. 1-11.",
        "[2] Y. Li, X. Yang, P. Sun, H. Qi, and S. Lyu, \"Celeb-DF: A large-scale challenging dataset for DeepFake forensics,\" in Proc. IEEE/CVF CVPR, 2020, pp. 3204-3213.",
        "[3] B. Dolhansky et al., \"The DeepFake Detection Challenge (DFDC) dataset,\" arXiv:2006.07397, 2020.",
        "[4] H. Khalid, S. Tariq, M. Kim, and S. S. Woo, \"FakeAVCeleb: A novel audio-video multimodal deepfake dataset,\" in Proc. NeurIPS Datasets & Benchmarks, 2021.",
        "[5] F.-A. Croitoru et al., \"MAVOS-DD: Multilingual audio-video open-set deepfake detection benchmark,\" arXiv:2505.11109, 2025.",
        "[6] J. Park and A. Owens, \"Community Forensics: Using thousands of generators to train fake image detectors,\" in Proc. IEEE/CVF CVPR, 2025, pp. 8245-8257.",
        "[7] M. Tan and Q. V. Le, \"EfficientNet: Rethinking model scaling for convolutional neural networks,\" in Proc. ICML (PMLR 97), 2019, pp. 6105-6114.",
        "[8] A. Dosovitskiy et al., \"An image is worth 16x16 words: Transformers for image recognition at scale,\" in Proc. ICLR, 2021.",
        "[9] J. Frank et al., \"Leveraging frequency analysis for deep fake image recognition,\" in Proc. ICML (PMLR 119), 2020, pp. 3205-3216.",
        "[10] R. Durall, M. Keuper, and J. Keuper, \"Watch your up-convolution: CNN based generative deep neural networks are failing to reproduce spectral distributions,\" in Proc. IEEE/CVF CVPR, 2020, pp. 7887-7896.",
        "[11] R. R. Selvaraju et al., \"Grad-CAM: Visual explanations from deep networks via gradient-based localization,\" in Proc. IEEE ICCV, 2017, pp. 618-626.",
        "[12] W. Wu, H. Peng, and S. Yu, \"YuNet: A tiny millisecond-level face detector,\" Mach. Intell. Res., vol. 20, no. 5, pp. 656-665, 2023.",
        "[13] K. Zhang, Z. Zhang, Z. Li, and Y. Qiao, \"Joint face detection and alignment using multitask cascaded convolutional networks,\" IEEE Signal Process. Lett., vol. 23, no. 10, pp. 1499-1503, 2016.",
        "[14] T. Jiang et al., \"RTMPose: Real-time multi-person pose estimation based on MMPose,\" arXiv:2303.07399, 2023.",
        "[15] T. Jiang, X. Xie, and Y. Li, \"RTMW: Real-time multi-person 2D and 3D whole-body pose estimation,\" arXiv:2407.08634, 2024.",
        "[16] K. Cho et al., \"Learning phrase representations using RNN encoder-decoder for statistical machine translation,\" in Proc. EMNLP, 2014, pp. 1724-1734.",
        "[17] A. Baevski, Y. Zhou, A. Mohamed, and M. Auli, \"wav2vec 2.0: A framework for self-supervised learning of speech representations,\" in Proc. NeurIPS, vol. 33, 2020, pp. 12449-12460.",
        "[18] J. S. Chung and A. Zisserman, \"Out of time: Automated lip sync in the wild,\" in Proc. ACCV Workshops, 2016, pp. 251-263.",
        "[19] A. Haliassos, K. Vougioukas, S. Petridis, and M. Pantic, \"Lips don't lie: A generalisable and robust approach to face forgery detection,\" in Proc. IEEE/CVF CVPR, 2021, pp. 5037-5047.",
        "[20] National Institute of Standards and Technology, \"Secure Hash Standard (SHS),\" FIPS PUB 180-4, Aug. 2015, doi: 10.6028/NIST.FIPS.180-4.",
        "[21] X. Yang, Y. Li, and S. Lyu, \"Exposing deep fakes using inconsistent head poses,\" in Proc. IEEE ICASSP, 2019, pp. 8261-8265.",
        "[22] K. Shiohara and T. Yamasaki, \"Detecting deepfakes with self-blended images,\" in Proc. IEEE/CVF CVPR, 2022, pp. 18720-18729.",
        "[23] Z. Yan, Y. Zhang, X. Yuan, S. Lyu, and B. Wu, \"DeepfakeBench: A comprehensive benchmark of deepfake detection,\" in Proc. NeurIPS Datasets & Benchmarks, 2023.",
        "[24] D. Cozzolino, A. Pianese, M. Niessner, and L. Verdoliva, \"Audio-visual person-of-interest DeepFake detection,\" in Proc. IEEE/CVF CVPRW, 2023, pp. 943-952.",
        "[25] Z. Cai et al., \"AV-Deepfake1M: A large-scale LLM-driven audio-visual deepfake dataset,\" in Proc. ACM MM, 2024, pp. 7414-7423.",
        "[26] S. Yan, Y. Xiong, and D. Lin, \"Spatial temporal graph convolutional networks for skeleton-based action recognition,\" in Proc. AAAI, 2018.",
        "[27] Z. Yang, A. Zeng, C. Yuan, and Y. Li, \"Effective whole-body pose estimation with two-stages distillation,\" in Proc. IEEE/CVF ICCVW, 2023, pp. 4210-4220.",
        "[28] S. Chen et al., \"WavLM: Large-scale self-supervised pre-training for full stack speech processing,\" IEEE J. Sel. Topics Signal Process., vol. 16, no. 6, pp. 1505-1518, 2022.",
        "[29] M. Sundararajan, A. Taly, and Q. Yan, \"Axiomatic attribution for deep networks,\" in Proc. ICML (PMLR 70), 2017, pp. 3319-3328.",
    ]
    for r in refs:
        pdf.write_col_text(safe(r), size=6.6, lh=2.68, align="J", space_after=0.65)

    out_pdf = PAPER_DIR / "PoseTrust_IEEE_Preview.pdf"
    pdf.output(str(out_pdf))
    print(f"Saved preview PDF: {out_pdf} ({out_pdf.stat().st_size:,} bytes, {pdf.page_no()} pages)")


def build_overleaf_zip():
    zip_path = PAPER_DIR / "PoseTrust_Overleaf_Bundle.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ("PoseTrust_IEEE_Paper.tex", "results_macros.tex", "references.bib"):
            zf.write(PAPER_DIR / fn, arcname=fn)
        for fp in sorted(FIG_DIR.glob("*.pdf")):
            zf.write(fp, arcname=f"figures/{fp.name}")
        for fp in sorted(FIG_DIR.glob("fig4_*.png")):
            zf.write(fp, arcname=f"figures/{fp.name}")
    print(f"Saved Overleaf ZIP: {zip_path} ({zip_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
    build_overleaf_zip()
