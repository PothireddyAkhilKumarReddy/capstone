# 🛡️ PoseTrust — System Architecture, Models & Forensic Reference (`v2.2.0`)

> **Project:** Explainable Audio-Visual Deepfake Detection Using Whole-Body Pose Dynamics for Forensic Video Authentication  
> **Portal Use-Case ID:** `KLCAP-2026-CYBER-05` · **Team:** Batch B-105 · **KL University CSE**

---

## 1. Complete Model Inventory — What Each Component Does

PoseTrust combines **specialized visual, spectral, geometric, audio, and cryptographic modules** because no single detector catches every manipulation type (face-swaps, AI diffusion images, voice clones, and lip-sync dubbing).

| # | Component / Model | File in Repo | What It Actually Does |
|---|---|---|---|
| **1** | **YuNet (ONNX) + MTCNN + Haar Fallback** | [backend/core/face_detector.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/face_detector.py) | Fast CPU face detection (`face_detection_yunet_2023mar.onnx`, largest-face-first tracking, MTCNN fallback, OpenCV Haar on supported builds) + **Laplacian blur/resolution quality checks (`NT-2`)**. |
| **2** | **EfficientNet-B0** (`backend/models/efficientnet_deepfake.pth`) | [backend/core/deepfake_model.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/deepfake_model.py) | **Primary Face-Swap Classifier.** Batched (`32`/pass) across **100% of video frames (zero skip)**. SHA-256 pinned in `backend/models/model_manifest.json`. |
| **3** | **CommunityForensics ViT** (`buildborderless/CommunityForensics-DeepfakeDet-ViT`) | [backend/core/ai_gen_detector.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/ai_gen_detector.py) | **Full-Frame AI Synthesis Detector (CVPR 2025).** Detects Gemini/Midjourney/SDXL synthesis on **unmodified full frames (`min(side) ≥ 192px`)** to avoid crop-resampling false positives. |
| **4** | **Grad-CAM 3-Panel** (`grad-cam`, class `1`) | [backend/core/gradcam.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/gradcam.py) | **Visual Explainability (XAI).** Hooks `backbone.conv_head` targeting the **Manipulation (class 1)** logit and exports **Original Face · Raw Activation Map · Overlay** (with PNG download). |
| **5** | **2D FFT Spectral Analyzer** (`128×128` Hann-Windowed FFT) | [backend/core/fft_analyzer.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/fft_analyzer.py) | Extracts **312 spectral features** (`32` radial + `12` angular + `4` band energy + `8` global stats + `256` pooled `16×16`) and renders 2D spectrum heatmaps. |
| **6** | **ViT-B/16 + `vit_fft_fusion.joblib`** | [backend/core/vit_extractor.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/vit_extractor.py) | `768`-dim patch embedding combined with `312`-dim FFT (`1,080`-dim) → trained `StandardScaler + LogisticRegression` exported by Colab. |
| **7** | **RTMW / RTMLib Lightweight** (`133` keypoints) | [backend/core/pose_estimator.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/pose_estimator.py) | Extracts `133` keypoints (`17` body, `6` foot, `68` face/lip, `42` hands) at ~5 FPS keyframes (`97 ms/f`), renders **3-panel Pose evidence (`Original | Overlay | Skeleton Only`) + PNG/JSON downloads**, and feeds 20 lip landmarks to lip-sync. |
| **8** | **Temporal Pose Dynamics (`TemporalPoseBiGRU`)** | [backend/core/pose_estimator.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/pose_estimator.py) | Runs trained **`TemporalPoseBiGRU`** (`backend/models/pose_temporal_gru.pth` from Colab) with confidence-masked trajectory fallback metrics (`jitter_index`, `frozen_limb_score`, `head_shoulder_sync`). |
| **9** | **Wav2Vec2 Voice Deepfake Classifier** (`mo-thecreator/Deepfake-audio-detection`) | [backend/core/audio_analyzer.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/audio_analyzer.py) | Mono `16 kHz` speech deepfake detection (up to 3 × 6s chunks), gated by active speech energy so quiet/ambient hums never trigger false alarms. |
| **10** | **Lag-Swept Lip-Voice Sync Engine** | [backend/core/audio_analyzer.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/audio_analyzer.py) | Interpolates RTMW 20-pt Mouth Aspect Ratio (`MAR`) and cross-correlates lip opening velocity vs. RMS energy across `[-3 .. +3]` frame lags. |
| **11** | **Multimodal Fusion + Safe Degraded Mode** | [backend/core/fusion.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/fusion.py) | Combines active streams (auto-upgrades to calibrated meta-model `multimodal_fusion.joblib` when trained via [training/train_multimodal_fusion.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/training/train_multimodal_fusion.py)), enforces **`NT-1` disagreement flags** and **`NT-2` `Inconclusive / Degraded Quality` (`conf ≤ 0.45`)** on low-res/blurry inputs. |

---

## 2. Cryptographic Integrity, SHA-256 & `CYBER-05` Security Controls

- **Streaming Evidence Hashing ([evidence.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/routes/evidence.py)):** Computes SHA-256 incrementally in `1 MB` chunks (`500 MB` cap, HTTP `413` on overflow), detects duplicates via SQLite index `idx_evidence_sha256`, and keeps original media separate from derived artifacts.
- **Model Integrity Pinning ([config.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/config.py), [model_manifest.json](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/models/model_manifest.json)):** Verifies SHA-256 checksums of **all 5 required artifacts** on startup (`NT-4`); mismatches trigger fail-secure degraded mode without crashing:
  - `efficientnet_deepfake.pth` — `dc12ed8a55ea6fb0...` (`17,649,995` bytes)
  - `vit_fft_fusion.joblib` — `a31fdd16d6f48882...` (`35,905` bytes)
  - `pose_temporal_gru.pth` — `ac56a812391eb30e...` (`544,171` bytes)
  - `multimodal_fusion.joblib` — `256b8d2675eee90b...` (`6,976` bytes)
  - `face_detection_yunet_2023mar.onnx` — `8f2383e4dd3cfbb4...` (`232,589` bytes)
- **Runtime Safeguards (`v2.2.0`):** `fusion.py` includes a `SimpleImputer._fill_dtype` forward-compat shim (`sklearn 1.6.1 → 1.9.1`), invokes `multimodal_fusion.joblib` only when both `pose` and `audio` are present (preventing `fill_value=0.0` from treating missing streams as Real), and removes the `vit_fft >= 0.65` hard veto. `pose_estimator.py` gates `TemporalPoseBiGRU` on `≥50%` frames having visible shoulders (`conf ≥ 0.4`).
- **Crash Recovery & Telemetry ([database.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/db/database.py), [telemetry.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/telemetry.py)):** `lifespan` marks interrupted jobs as `failed` (`NT-5`), measures startup recovery via `time.monotonic()`, and emits structured JSONL events to `backend/storage/logs/telemetry.jsonl`.
- **Report Integrity Digest ([report_generator.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/core/report_generator.py)):** Generates a **3-page visual forensic PDF** embedding metadata, outcome, degraded alerts, quality metrics, SHA-256 custody hashes, timeline chart, 3-panel Grad-CAM, 2D FFT spectra, 3-panel Pose overlay, and limitations.
- **Forensic Boundary:** SHA-256 proves byte-level integrity *after intake*; it does **not** prove authenticity of the original recording.

---

## 3. End-to-End Architecture & Verification Scripts

```
frontend/ (6-page studio, Light/Dark Slate & Indigo theme, Chart.js, Canvas)
   ├─► POST /api/evidence/upload     (1 MB chunked SHA-256 + duplicate check + 500 MB cap)
   ├─► POST /api/analyze/{id}        (Zero-skip face scan, YuNet, quality checks, 3-panel artifacts)
   ├─► GET  /api/jobs/{job_id}       (Live progress polling)
   ├─► GET  /api/results/{id}        (3-panel Grad-CAM/Pose, FFT, Audio, Timeline, Radar, Custody)
   ├─► GET  /api/report/{id}/pdf     (3-page visual forensic PDF report)
   ├─► GET  /api/models              (Live checkpoint metadata + 10-component specs)
   └─► GET  /api/system/status       (Config schema, SHA-256 integrity, recovery ms, telemetry)
```

### Verification & Training Entry Points
- **Verified v2.2 Benchmarks ([evidence_manifest.json](file:///c:/Users/akhil/OneDrive/Documents/capstone/backend/models/evidence_manifest.json)):** `EfficientNet-B0` O2 Clean ROC-AUC **`0.9981`** (FPR `1.76%`, FNR `2.64%`), Compressed `0.5x + JPEG q=40` **`0.9866`** (FPR `2.16%`, FNR `12.44%`), Unseen O3 **`0.6216`** (FPR `1.60%`, FNR `96.48%`), `ViT-B/16 + FFT (1,080-d)` **`0.7908`**, `TemporalPoseBiGRU` 5-fold OOF **`0.7461`**, Calibrated Multimodal Fusion **`0.7667`**.
- **O2 Reference Check (`FR-2`):** `python backend/eval_o2_reference.py` (`passed: true`, `204.0 ms`)
- **CYBER-05 Acceptance & `NT-1..NT-5` (`D5`):** `python tests/run_acceptance.py` (`7/7 PASS`, `KPI-6 p95=31.55ms`)
- **Live API Integration & Contracts:** `python tests/test_api_integration.py` (`9/9 PASS`)
- **Unified 4-Model Training (Colab T4):** [training/train_colab.ipynb](file:///c:/Users/akhil/OneDrive/Documents/capstone/training/train_colab.ipynb) (trains & zips `efficientnet_deepfake.pth`, `vit_fft_fusion.joblib`, `pose_temporal_gru.pth`, `multimodal_fusion.joblib`, and manifests)
- **Standalone Temporal Pose BiGRU Trainer:** [training/train_pose_temporal.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/training/train_pose_temporal.py)
- **Standalone Calibrated Fusion Trainer:** [training/train_multimodal_fusion.py](file:///c:/Users/akhil/OneDrive/Documents/capstone/training/train_multimodal_fusion.py)
- **CYBER-05 Checklist, KPI-2 Rubric & Operating Guide:** [docs/CYBER-05_CHECKLIST_AND_RUBRIC.md](file:///c:/Users/akhil/OneDrive/Documents/capstone/docs/CYBER-05_CHECKLIST_AND_RUBRIC.md), [docs/OPERATING_GUIDE.md](file:///c:/Users/akhil/OneDrive/Documents/capstone/docs/OPERATING_GUIDE.md)
