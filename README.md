# 🛡️ PoseTrust — Explainable Multimodal Deepfake Forensics

**Explainable Audio-Visual Deepfake Detection Using Whole-Body Pose Dynamics for Forensic Video Authentication**  
*KL University · Department of CSE · Batch B-105 (`KLCAP-2026-CYBER-05`)*

---

## Architecture Overview

PoseTrust separates its **Python FastAPI ML Backend** (`backend/`) from its **6-Page Forensic Web UI** (`frontend/`):

- **Visual Stream:** **YuNet (ONNX)** / MTCNN / Haar face detection + fine-tuned **EfficientNet-B0** (face-swaps) + **CommunityForensics ViT** (`buildborderless/CommunityForensics-DeepfakeDet-ViT`, AI portraits) + **3-panel Grad-CAM** attribution (`Original | Raw Heatmap | Overlay`)
- **Spectral Stream:** **128×128 Hann-windowed 2D FFT** (`312-dim` descriptors + spectrum heatmap) + **ViT-B/16** (`768-dim`) & trained `vit_fft_fusion.joblib` (`1,080-dim`)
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

### 2. Trained Weights (`backend/models/` — SHA-256 Verified)
All 5 pinned runtime artifacts are included and verified against `backend/models/model_manifest.json`:
- `efficientnet_deepfake.pth` — EfficientNet-B0 (`epoch 10`, `val_acc=0.982`, `val_auc=0.9985`)
- `vit_fft_fusion.joblib` — `1,080-dim` `ViT-B/16 + 2D FFT` classifier
- `pose_temporal_gru.pth` — `TemporalPoseBiGRU` trajectory classifier
- `multimodal_fusion.joblib` — Calibrated multimodal meta-classifier (`MAVOS-DD`)
- `face_detection_yunet_2023mar.onnx` — OpenCV YuNet CPU face detector

*(To retrain all 4 models on Colab T4 GPU, use `training/train_colab.ipynb` — verified Kaggle slugs + ungated Hugging Face `Wan-fen52/MAVOS-DD` audio+video clips.)*

### 2B. Verified CP-II v2.2 Benchmark Summary (`evidence_manifest.json`)
| Model / Split | ROC-AUC | FPR | FNR |
|---|---:|---:|---:|
| `EfficientNet-B0` · O2 Clean (`n=5,000`) | **0.9981** | 1.76% | 2.64% |
| `EfficientNet-B0` · Compressed `0.5x + JPEG q=40` | **0.9866** | 2.16% | 12.44% |
| `EfficientNet-B0` · O3 Unseen Method (`n=5,000`) | **0.6216** | 1.60% | 96.48% |
| `ViT-B/16 + 2D FFT` (1,080-d) | **0.7908** | — | — |
| `TemporalPoseBiGRU` (5-fold OOF) | **0.7461** | — | — |
| Calibrated Multimodal Fusion (`MAVOS-DD`) | **0.7667** | — | — |

*(Automated checks: `python backend/eval_o2_reference.py`, `python tests/run_acceptance.py` [7/7 PASS, `KPI-6 p95=31.55ms`], `python tests/test_api_integration.py` [9/9 PASS].)*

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
