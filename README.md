# 🛡️ PoseTrust — Explainable Multimodal Deepfake Forensics

**Explainable Audio-Visual Deepfake Detection Using Whole-Body Pose Dynamics for Forensic Video Authentication**  
*KL University · Department of CSE · Batch B-105 (`KLCAP-2026-CYBER-05`)*

---

## Architecture Overview

PoseTrust separates its **Python FastAPI ML Backend** (`backend/`) from its **6-Page Forensic Web UI** (`frontend/`):

- **Visual Stream:** **YuNet (ONNX)** / MTCNN / Haar face detection + fine-tuned **EfficientNet-B0** (face-swaps) + **CommunityForensics ViT** (`buildborderless/CommunityForensics-DeepfakeDet-ViT`, AI portraits) + **3-panel Grad-CAM** attribution (`Original | Raw Heatmap | Overlay`)
- **Spectral Stream:** **128×128 Hann-windowed 2D FFT** (`312-dim` descriptors + spectrum heatmap) + optional **ViT-B/16** (`768-dim`) & trained `vit_fft_fusion.joblib` (`1,080-dim`)
- **Whole-Body Pose Stream:** **RTMW / RTMLib Lightweight (`133-keypoint`)** + **3-panel pose overlay & PNG/JSON export** + **Temporal Pose Dynamics** (confidence-masked jitter, frozen limbs, head-shoulder sync) + interactive **HTML5 Canvas skeleton player**
- **Audio & Lip-Sync Stream:** **Wav2Vec2** voice-clone detection + lag-swept **RTMW 20-point Lip-Aperture (MAR)** vs speech energy sync
- **Forensics, Custody & CYBER-05 Safety:** **SHA-256** streaming upload (`500 MB` cap), duplicate detection, **model SHA-256 integrity checks (`NT-4`)**, **low-res/blur degraded-mode guardrails (`NT-1`/`NT-2`)**, telemetry logs, **multi-page visual PDF reports**, and automated **O2/acceptance harnesses** (`backend/eval_o2_reference.py`, `tests/run_acceptance.py`)

📖 See [ARCHITECTURE_AND_MODELS.md](ARCHITECTURE_AND_MODELS.md) for a detailed explanation of every model and how SHA-256 works.

---

## Quick Start (Local)

### 1. Install Dependencies
```powershell
pip install -r backend/requirements.txt
```

### 2. Place Trained Weights
Ensure `efficientnet_deepfake.pth` is in `backend/models/`.  
*(To retrain for 10 epochs on Celeb-DF v2, use `training/train_colab.ipynb` in Google Colab.)*

### 3. Run the Server
```powershell
cd backend
python -m uvicorn main:app
```
Open **http://127.0.0.1:8000** in your browser.

### 4. Share With Team via ngrok (Optional)
In a second terminal from the root folder:
```powershell
python share_ngrok.py
```

---

## Project Structure

```
capstone/
├── backend/                     # FastAPI REST API + Multimodal ML Engine + SQLite
│   ├── main.py                  # App entry point, CORS, static mounts
│   ├── db/database.py           # SQLite registry, duplicate checks, jobs, results
│   ├── routes/                  # /api/evidence, /api/analyze, /api/history, /api/report
│   ├── core/                    # ML models (EfficientNet, AI-Gen, FFT, ViT, RTMW Pose, Wav2Vec2, Grad-CAM)
│   ├── models/                  # Trained .pth weights
│   ├── Dockerfile & render.yaml # Cloud backend deployment
│   └── requirements.txt
├── frontend/                    # Separated 6-Page Web Application
│   ├── index.html               # Command Center
│   ├── analyze.html             # Evidence Intake & Zero-Skip Pipeline
│   ├── results.html             # Forensic Investigation Dashboard
│   ├── history.html             # Evidence Registry & Compare
│   ├── benchmarks.html          # Report Metrics & Leakage Audit Charts
│   ├── about.html               # Objectives O1-O5 & Team Credits
│   ├── css/styles.css           # Theme variables & styling
│   ├── js/                      # API client, Canvas skeleton, Chart.js controllers
│   └── vercel.json              # Vercel static deployment config
├── training/train_colab.ipynb   # Google Colab training notebook
├── ARCHITECTURE_AND_MODELS.md   # Full guide to every model & SHA-256
└── share_ngrok.py               # Public URL tunneling helper
```
