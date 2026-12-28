# PoseTrust — CYBER-05 Evidence, Source-to-Claim Map, Threat Model & KPI-2 Rubric

> **Canonical ID:** `CYBER-05` (`KLCAP-2026-CYBER-05`) · **Team:** Batch B-105 · **KL University CSE**  
> **Architecture Version:** `v2.2.0` (FastAPI + 6-Page Forensic Web Studio + 4 Trained Models + ONNX/PyTorch ML Pipeline)

---

## 1. Deliverables Status (`D1–D7`)

| ID | Official Deliverable | Repository Artifact / Status |
| :--- | :--- | :--- |
| **D1** | Charter, requirements, boundary, architecture & source-to-claim map | This file + [ARCHITECTURE_AND_MODELS.md](../ARCHITECTURE_AND_MODELS.md) + `docs/evidence_manifest.template.json` |
| **D2** | Reproducible O2 reference (frequency/artefact features + oracle + resource profile) | `backend/eval_o2_reference.py` → `docs/o2_reference_report.json` (`passed: true`, `204.0 ms`) |
| **D3** | O3 cross-manipulation generalisation (unseen methods) | **Completed** via `training/train_colab.ipynb` → `backend/models/evidence_manifest.json` (`O2 Clean AUC 0.9981`, `Compressed 0.5x+q40 AUC 0.9866`, `Unseen O3 AUC 0.6216`, `ViT+FFT 0.7908`, `Pose BiGRU OOF 0.7461`, `Fusion 0.7667`) |
| **D4** | Complete operable system w/ telemetry, degraded mode & recovery | `backend/` + `frontend/` (`v2.2.0`), 4 trained models + YuNet ONNX (`5/5 SHA-256 verified`), 3-panel Grad-CAM & Pose, multi-page PDF, `GET /api/system/status` |
| **D5** | Automated acceptance harness (`AC-1..AC-4`, `KPI-4`, `KPI-6`, `NT-1..NT-5`) | `tests/run_acceptance.py` → `docs/acceptance_report.json` (`7/7 PASS`, `KPI-6 p95=31.55ms`) + `tests/test_api_integration.py` (`9/9 PASS`) |
| **D6** | Versioned repo, manifest, install/operating guide & runbook | `README.md` + `docs/OPERATING_GUIDE.md` + `backend/models/model_manifest.json` (5 pinned artifacts) + `backend/models/evidence_manifest.json` |
| **D7** | Final report, poster, demo video & individual contribution logs | Software & verified metrics complete — pending final team report/poster/demo video & 2-rater KPI-2 log |

---

## 2. Source-to-Claim Map & Threat Model Summary

- **Reference Sources:** `Celeb-DF v2`, `FaceForensics++ C23`, `MAVOS-DD` (audio+video talking-head benchmark), `Community Forensics` (CVPR 2025).
- **Primary Threats:**
  1. Unseen face-swap/reenactment generators (`NT-1`) → Mitigated by multi-dataset compression-augmented training + cross-stream disagreement flagging (`uncertainty_flags`).
  2. Heavy social-media compression / downscaling / blur (`NT-2`, `NT-3`) → Mitigated by `compute_frame_quality()` (Laplacian sharpness & resolution gate) forcing **`Inconclusive / Degraded Quality`** (`confidence <= 0.45`) instead of high-confidence `"Real"`.
  3. Tampered or swapped model weights / stale configs (`NT-4`) → Mitigated by `model_manifest.json` SHA-256 verification on startup & degraded status on mismatch.
  4. Mid-job crashes leaving stuck DB jobs (`NT-5`) → Mitigated by `recover_stale_jobs()` + startup `recovery_check` telemetry log (`time.monotonic()`).
  5. Malicious filenames / oversized uploads → Mitigated by `500 MB` chunked streaming limit (`413`), Latin-1 PDF sanitization, and `API.escapeHtml()`.
- **Trust Boundary:** SHA-256 proves byte-level integrity *after intake* — it does **not** certify original authenticity. All verdicts support human-led review.

---

## 3. Frozen KPI-2 Cross-Manipulation Generalisation Rubric (`0–100`)

Evaluate on at least **two independent raters** before finalizing CP-II results (`KPI-2 >= 80/100` and `>= O2 + 5`).

| Criterion (20 pts each) | `0` Anchor | `50` Anchor | `80` Anchor | `100` Anchor |
| :--- | :--- | :--- | :--- | :--- |
| **1. Unseen-Method Detection** | Fails to separate unseen fakes (AUC < 0.60) | Weak separation (0.60–0.74) | Solid unseen-method AUC (0.75–0.84) | Strong unseen-method AUC (≥ 0.85) |
| **2. Compression Robustness (c23/c40)** | High-confidence miss on compressed clips | Flags degradation inconsistently | Properly flags `Degraded` or detects c23 | Accurate on c23/c40 + clean safe fallback |
| **3. Modality Attribution Clarity** | Single opaque label only | Partial scores without explanation | 3-panel Grad-CAM + Pose + FFT + Audio | Complete visual PDF + calibrated uncertainty |
| **4. Reproducibility & Provenance** | Undocumented weights/splits | Partial notes, unpinned hashes | Versioned manifest + one-command O2 | Clean rebuild passes `eval_o2` & `acceptance` |
| **5. Safe Failure Handling (`NT-1..5`)** | False high-confidence verdicts | Manual inspection catches failures | All 5 negative tests contained | All 5 NTs pass automatically + recovery logged |
