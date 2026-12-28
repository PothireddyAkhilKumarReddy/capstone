# PoseTrust v2.1.0 — Operating Guide & Recovery Runbook (`D6`)

## 1. Install Dependencies
```powershell
cd C:\Users\akhil\OneDrive\Documents\capstone
pip install -r backend/requirements.txt
```
*(Required weights in `backend/models/`: `efficientnet_deepfake.pth`, `face_detection_yunet_2023mar.onnx`, and pinned hashes in `model_manifest.json`. After running `training/train_colab.ipynb`, unzip all 4 trained models — `efficientnet_deepfake.pth`, `vit_fft_fusion.joblib`, `pose_temporal_gru.pth`, `multimodal_fusion.joblib` — into `backend/models/`.)*

## 2. Start the Local Server
```powershell
cd C:\Users\akhil\OneDrive\Documents\capstone\backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** (includes **Light / Dark theme toggle** in the navbar).

## 3. Environment Configuration (`backend/config.py`)
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `POSETRUST_MAX_UPLOAD_MB` | `500` | Max streamed upload size before HTTP `413` |
| `POSETRUST_MIN_AI_SIDE` | `192` | Min frame side (px) for `CommunityForensics ViT` |
| `POSETRUST_MIN_RELIABLE_SIDE` | `180` | Min frame side (px) before `NT-2` degraded warning |
| `POSETRUST_MIN_SHARPNESS` | `25.0` | Min Laplacian variance before blur warning |
| `POSETRUST_UNCERTAINTY_GAP` | `0.55` | Cross-stream gap that emits `NT-1` disagreement flag |
| `POSETRUST_STRICT_INTEGRITY` | `1` | Enforce degraded mode on model SHA-256 mismatch (`NT-4`) |

## 4. Verification & Reproducibility Commands
```powershell
# Compile check
python -m compileall -q backend share_ngrok.py

# One-command O2 reference check (outputs docs/o2_reference_report.json)
python backend/eval_o2_reference.py

# Optional O2 dataset evaluation (with real/ and fake/ folders)
python backend/eval_o2_reference.py --dataset-dir path/to/test_split

# Automated CYBER-05 acceptance & NT-1..NT-5 harness (30-trial KPI-6 recovery)
python tests/run_acceptance.py
```

## 5. Key API Endpoints
- `GET /api/health` — Online/degraded status, active face detector, integrity flag.
- `GET /api/models` — Live `efficientnet_deepfake.pth` metadata + 10-model pipeline spec.
- `GET /api/system/status` — Versioned config, SHA-256 integrity checks, recovery timing & telemetry summary.
- `GET /api/telemetry?limit=25` — Structured JSONL event audit log (`backend/storage/logs/telemetry.jsonl`).
- `POST /api/evidence/upload` — Streaming SHA-256 upload (`1 MB` chunks, duplicate check).
- `POST /api/analyze/{evidence_id}` → `GET /api/jobs/{job_id}` → `GET /api/results/{evidence_id}`.
- `GET /api/report/{evidence_id}/pdf` — Multi-page visual forensic PDF report.

## 6. Degraded-Mode & Recovery Procedure (`NT-4` / `NT-5`)
1. If `/api/health` returns `"status": "degraded"` or `Benchmarks → Live CYBER-05` shows `DEGRADED MODE`, inspect `GET /api/system/status` → `model_integrity.issues`.
2. Restore trusted `.pth`/`.onnx` weights matching `backend/models/model_manifest.json` (or update `model_manifest.json` **only** after retraining in Colab and verifying `evidence_manifest.json`).
3. Restart `uvicorn` — `lifespan` automatically runs `recover_stale_jobs()` and re-verifies SHA-256 hashes, emitting a `recovery_check` event to `telemetry.jsonl`.
4. Re-run `python tests/run_acceptance.py` to confirm `kpi4_unsafe_or_failed_count == 0`.
