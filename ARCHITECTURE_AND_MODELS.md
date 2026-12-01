# 🛡️ PoseTrust — System Architecture, Models & Forensic Reference

> **Project:** Explainable Audio-Visual Deepfake Detection Using Whole-Body Pose Dynamics for Forensic Video Authentication  
> **Portal Use-Case ID:** `KLCAP-2026-CYBER-05` · **Team:** Batch B-105 · **KL University CSE**

---

## 1. Complete Model Inventory — What Each Model Does

PoseTrust combines **multiple specialized models** because no single model catches every type of synthetic media (face-swaps, AI diffusion images, voice clones, and lip-sync dubbing each leave different traces).

| # | Component / Model | File in Repo | What It Actually Does |
|---|---|---|---|
| **1** | **MTCNN + OpenCV Haar Fallback** (`facenet-pytorch`) | [backend/core/face_detector.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/face_detector.py) | Detects and crops faces (`224×224` RGB) with relaxed confidence thresholding (`>=0.85` / `>=0.70`) and automatic OpenCV Haar cascade fallback on blurry video frames. |
| **2** | **EfficientNet-B0** (Trained on Celeb-DF v2, `backend/models/efficientnet_deepfake.pth`) | [backend/core/deepfake_model.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/deepfake_model.py) | **Primary Face-Swap Classifier.** Fine-tuned CNN that detects subtle facial texture, skin-blending boundary seams, and warping artifacts typical of face-swap deepfakes. Runs in batches of 32 faces across **100% of video frames (zero skip)**. |
| **3** | **CommunityForensics AI-Generation Detector** (`buildborderless/CommunityForensics-DeepfakeDet-ViT`) | [backend/core/ai_gen_detector.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/ai_gen_detector.py) | **Full-Frame AI Synthesis Detector (CVPR 2025).** ViT-Small trained across 4,803 generators to catch Gemini/Midjourney/SDXL synthesis. Runs ONLY on unmodified full frames with `min(side) >= 192px` so resized sub-crops or tiny compressed video crops don't trigger resampling false positives. |
| **4** | **Grad-CAM** (`grad-cam`, `BinaryClassifierOutputTarget(1)`) | [backend/core/gradcam.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/gradcam.py) | **Visual Explainability (XAI).** Hooks into `EfficientNet-B0.backbone.conv_head` gradients targeting the **Manipulation (class 1)** logit to highlight facial regions driving forgery predictions on peak suspicious frames. |
| **5** | **2D FFT Spectral Analyzer** (`128×128` Hann-Windowed FFT) | [backend/core/fft_analyzer.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/fft_analyzer.py) | **Frequency-Domain Forensics.** Converts face crops to `128×128` grayscale, subtracts the mean, applies a 2D Hann window, and computes the logarithmic 2D Fast Fourier Transform `S(u,v) = log(1 + |F(u,v)|)`. Extracts **312 spectral features** (`32` radial + `12` angular + `4` band-energy + `8` global stats + `256` pooled `16×16`) and exports a visual 2D spectrum heatmap. |
| **6** | **ViT-B/16 Spatial Feature Extractor** (`timm`, optional toggle) | [backend/core/vit_extractor.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/vit_extractor.py) | **Patch-Based Spatial Embedding.** Splits a `224×224` face into `196` patches (`16×16`) and extracts a `768`-dim transformer embedding that pairs with the `312`-dim FFT vector (`1,080`-dim Spatial-Frequency Fusion). |
| **7** | **RTMW / RTMLib Lightweight Pose Estimator** (ONNX Runtime, `133` keypoints) | [backend/core/pose_estimator.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/pose_estimator.py) | **Whole-Body & Lip Geometry.** Extracts **133 landmarks per person** (`17` body, `6` feet, `68` facial/lip, `42` hands) in `lightweight` ONNX mode at ~5 FPS keyframes (>3× faster per frame). Measures anatomical coverage, feeds **20 lip landmarks** into lip-sync analysis, and drives the interactive HTML5 Canvas skeleton player. |
| **8** | **Temporal Pose Dynamics Analyzer** (Confidence-Masked Trajectory Analysis) | [backend/core/pose_estimator.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/pose_estimator.py) | **Motion Consistency.** Masks out unseen/low-confidence (`<0.4`) limbs so headshot crops don't pollute limb stats, normalizes visible keypoints by shoulder/head scale, and flags **joint jitter**, **frozen upper-body limbs**, and **head-shoulder desynchronization**. *(Disabled for single static images.)* |
| **9** | **Wav2Vec2 Audio Deepfake Classifier** (`mo-thecreator/Deepfake-audio-detection`) | [backend/core/audio_analyzer.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/audio_analyzer.py) | **Speech & Voice-Clone Forensics.** Extracts mono `16 kHz` audio via `ffmpeg` and classifies speech segments to detect AI-cloned, TTS, or spliced voices when someone alters what a speaker says. |
| **10** | **Lag-Swept Lip-Voice Sync Engine** (`librosa` + RTMW Lip Aperture MAR) | [backend/core/audio_analyzer.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/audio_analyzer.py) | **Audio-Visual Synchronization.** Computes normalized Mouth Aspect Ratio (MAR) from RTMW's inner/outer lip landmarks and cross-correlates lip opening velocity against speech RMS energy across frame lag offsets `[-3 .. +3]`, flagging lag shifts and speech-during-closed-lips segments. |
| **11** | **Multimodal Fusion Engine** | [backend/core/fusion.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/fusion.py) | Combines active streams (`Visual`, `Spectral`, `Pose`, `Audio`) with strong-evidence safeguards (so a clear face-swap, AI portrait, cloned voice, or severe lip desync isn't masked by neutral streams) into `Potential Manipulation`, `No Strong Indication`, or `Insufficient Evidence`. |

---

## 2. What SHA-256 Does in PoseTrust (Forensic Integrity & Chain of Custody)

Every file submitted to PoseTrust passes through **SHA-256 cryptographic hashing** ([backend/routes/evidence.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/routes/evidence.py) & [backend/core/hash_utils.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/hash_utils.py)):

1. **Unique Evidence Fingerprinting:**
   - When an image or video is uploaded, FastAPI computes a **64-character hexadecimal SHA-256 digest** of the exact raw bytes (`hashlib.sha256(content).hexdigest()`), and assigns an Evidence ID (e.g. `PT-9408BD1A-FDF8`).
   - Even changing **1 single pixel or 1 byte** in the file produces a completely different SHA-256 hash.
2. **Automatic Duplicate Evidence Detection:**
   - Before saving a new record, PoseTrust queries the SQLite `evidence_records` table (`idx_evidence_sha256`) for any previously registered submission with the identical SHA-256 hash.
   - If found, the UI immediately badges the upload as **`Duplicate of PT-XXXX`**, preventing redundant confusion and linking straight to the prior record.
3. **Immutable Evidence Separation:**
   - Original uploaded media is stored untouched in `backend/storage/uploads/`, completely separate from derived artifacts (face crops, Grad-CAM heatmaps, FFT spectra in `backend/storage/artifacts/`) and SQLite metadata (`backend/storage/posetrust.db`).
4. **Report Integrity Digest:**
   - When an investigation completes, PoseTrust computes a second SHA-256 digest (`report_hash`) over the deterministic verdict, scores, timestamp, and input file hash, and embeds both hashes into the downloadable **Forensic PDF Report** ([backend/core/report_generator.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/report_generator.py)).
5. **Forensic Boundary (Important for Viva / Presentation):**
   - **SHA-256 proves file integrity and traceability** (that the analyzed file matches the uploaded bytes and hasn't been tampered with after submission). **SHA-256 alone does NOT prove whether a video's content is real or deepfaked** — that is what the ML pipeline evaluates.

---

## 3. End-to-End Architecture & Data Flow

```
User Browser (frontend/ — 6-Page Forensic Studio)
   │
   ├─► 1. POST /api/evidence/upload
   │       └─► Computes SHA-256, checks SQLite duplicates, preserves raw file, returns Evidence ID
   │
   ├─► 2. POST /api/analyze/{evidence_id}  (Background Task)
   │       ├─► Streams 100% of frames sequentially (zero frame skip)
   │       ├─► MTCNN / OpenCV Haar -> Face crops -> Batched EfficientNet-B0 + Grad-CAM (Class 1)
   │       ├─► CommunityForensics ViT (unmodified full frames >= 192px)
   │       ├─► 128×128 Hann-Windowed 2D FFT -> 312-dim + spectrum PNG
   │       ├─► RTMW Lightweight -> 133 keypoints (~5 FPS) + Confidence-Masked Pose Dynamics + 20-pt Lip MAR
   │       ├─► ffmpeg + librosa + Wav2Vec2 -> Voice Deepfake + Lag-Swept Lip-Sync
   │       └─► Fusion Engine -> Saves JSON results + report_hash to SQLite
   │
   ├─► 3. GET /api/jobs/{job_id}       (Live 5-stage progress polling)
   ├─► 4. GET /api/results/{id}        (Dashboard: Timeline, Radar, Grad-CAM, FFT, Canvas Skeleton, Audio)
   ├─► 5. GET /api/history & /compare  (SQLite Evidence Registry + 2-way comparison)
   └─► 6. GET /api/report/{id}/pdf     (Downloadable Forensic PDF Report)
```

---

## 4. Tech Stack & Folder Map

- **Backend (`backend/`, 100% Python):** FastAPI, Uvicorn, SQLite3, PyTorch, `timm`, `facenet-pytorch`, `grad-cam`, `transformers`, `rtmlib`, `onnxruntime`, `librosa`, `opencv-python-headless`, `fpdf2`
- **Frontend (`frontend/`, Zero Streamlit):** HTML5, CSS3 (centralized theme tokens in [styles.css](file:///c:/Users/akhil/OneDrive/Documents/capstone/frontend/css/styles.css)), Vanilla ES6 JavaScript, Chart.js 4, HTML5 Canvas
- **Training (`training/`):** [train_colab.ipynb](file:///c:/Users/akhil/OneDrive/Documents/capstone/training/train_colab.ipynb) (Google Colab T4 GPU notebook with JPEG/downscale compression degradation & multi-dataset support)
- **Deployment & Sharing:**
  - Local: `cd backend && python -m uvicorn main:app` → `http://127.0.0.1:8000`
  - Team Sharing: `python share_ngrok.py` (tunnels port `8000`)
  - Cloud: `frontend/` on **Vercel** (`vercel.json`) + `backend/` on **Hugging Face Spaces / Render** (`Dockerfile`, `render.yaml`)
