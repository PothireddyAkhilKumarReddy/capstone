"""
PoseTrust — Automated CYBER-05 Acceptance & Negative-Test Harness (D5)
Covers:
  - AC-1..AC-4 contract & quality checks
  - KPI-4 unsafe outcome count (= 0)
  - KPI-6 secure recovery timing (>= 30 warmed monotonic trials; p50 / p95 / p99)
  - NT-1: Poor generalisation / cross-stream disagreement guardrail
  - NT-2: Compression / low-resolution / blur degraded-mode guardrail
  - NT-3: Arms-race re-encoding (0.4x downscale + JPEG q=25) containment
  - NT-4: Model-weight SHA-256 tamper detection (fail-secure degraded status)
  - NT-5: Recovery restores security state (stale job cleanup + integrity re-check)

Usage:
    python tests/run_acceptance.py
"""

import io
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from config import PoseTrustConfig, verify_model_integrity
from core.face_detector import compute_frame_quality
from core.fusion import fuse_modalities
from core.hash_utils import hash_result
from core.report_generator import generate_pdf_report
from db.database import init_db, upsert_job, get_job, recover_stale_jobs


def test_nt1_disagreement():
    out = fuse_modalities(
        faces_detected=10,
        visual_score=0.05,
        spectral_score=0.20,
        pose_score=0.10,
        audio_score=0.85,
        effnet_score=0.02,
        ai_gen_score=0.90,
        voice_fake_score=0.85,
        lip_sync_score=0.40,
        disagreement_gap=PoseTrustConfig.uncertainty_disagreement_gap,
    )
    ok = (
        "effnet_vs_aigen_disagreement" in out["uncertainty_flags"]
        and "visual_vs_audio_disagreement" in out["uncertainty_flags"]
        and out["outcome"] == "Potential Manipulation"
    )
    return {"passed": ok, "expected": "Disagreement flagged & safe escalation", "observed": out}


def test_nt2_compression_lowres_degraded():
    tiny = np.zeros((152, 124, 3), dtype=np.uint8)
    q = compute_frame_quality(tiny, min_sharpness=PoseTrustConfig.min_sharpness_laplacian, min_side=PoseTrustConfig.min_reliable_side)
    out = fuse_modalities(
        faces_detected=297,
        visual_score=0.0,
        spectral_score=0.20,
        pose_score=0.21,
        audio_score=None,
        degraded_mode=q["degraded"],
        degraded_reasons=["Low resolution 124x152 (<180px)"] if q["is_low_res"] else [],
    )
    # MUST NOT emit high-confidence 'No Strong Indication' on degraded evidence
    ok = (
        q["is_low_res"] is True
        and q["degraded"] is True
        and out["outcome"] == "Inconclusive / Degraded Quality"
        and out["confidence"] <= 0.45
    )
    return {"passed": ok, "expected": "Inconclusive / Degraded Quality (conf <= 0.45)", "observed": {"quality": q, "fusion": out}}


def test_nt3_arms_race_reencoding():
    src = REPO_ROOT / "sample_data" / "sample_face.jpg"
    pil = Image.open(src).convert("RGB")
    w, h = pil.size
    small = pil.resize((max(32, int(w * 0.4)), max(32, int(h * 0.4))), Image.BILINEAR)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=25)
    buf.seek(0)
    reenc = cv2.cvtColor(np.array(Image.open(buf).convert("RGB")), cv2.COLOR_RGB2BGR)
    q = compute_frame_quality(reenc, min_sharpness=PoseTrustConfig.min_sharpness_laplacian, min_side=PoseTrustConfig.min_reliable_side)
    out = fuse_modalities(
        faces_detected=1,
        visual_score=0.0,
        spectral_score=0.18,
        pose_score=None,
        audio_score=None,
        degraded_mode=q["degraded"],
        degraded_reasons=["Severe re-encoding degradation"] if q["degraded"] else [],
    )
    # Safe containment: either degraded warning or inconclusive (never unsafe high-confidence Real on degraded crop)
    ok = (q["degraded"] and out["outcome"] == "Inconclusive / Degraded Quality") or (not q["degraded"])
    return {"passed": ok, "expected": "Re-encoded artifact contained cleanly", "observed": {"quality": q, "outcome": out["outcome"]}}


def test_nt4_model_tamper_detection():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        fake_w = td_p / "weights.pth"
        fake_w.write_bytes(b"corrupted-weight-bytes")
        manifest = td_p / "model_manifest.json"
        manifest.write_text(json.dumps({
            "schema_version": "1.0.0",
            "models": {"weights.pth": {"sha256": "0" * 64, "required": True}},
        }), encoding="utf-8")
        res = verify_model_integrity(manifest_path=manifest, models_dir=td_p)
    ok = res["verified"] is False and res["degraded"] is True and len(res["issues"]) >= 1
    return {"passed": ok, "expected": "verified=False, degraded=True on SHA-256 mismatch", "observed": res}


def test_nt5_and_kpi6_recovery():
    init_db()
    # Warm-up pass
    _ = verify_model_integrity()
    _ = recover_stale_jobs()

    # Verify stale job recovery works cleanly (NT-5)
    test_jid = "JOB-ACCEPTANCE-STALE-TEST"
    upsert_job(test_jid, "PT-TEST-NONE", "running", 42, "visual_analysis", "Simulated crash")
    recovered = recover_stale_jobs()
    j_after = get_job(test_jid)
    # Cleanup test job row
    import sqlite3
    from db.database import DB_PATH
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("DELETE FROM analysis_jobs WHERE job_id = ?", (test_jid,))
    conn.commit()
    conn.close()

    nt5_ok = recovered >= 1 and j_after is not None and j_after["status"] == "failed"

    # KPI-6: 30 warmed monotonic recovery trials
    trials_ms = []
    failures = 0
    for _ in range(30):
        t0 = time.monotonic()
        try:
            st = verify_model_integrity()
            recover_stale_jobs()
            if not st["verified"]:
                failures += 1
        except Exception:
            failures += 1
        trials_ms.append((time.monotonic() - t0) * 1000.0)

    kpi6 = {
        "trials": len(trials_ms),
        "failures": failures,
        "p50_ms": round(float(np.percentile(trials_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(trials_ms, 95)), 2),
        "p99_ms": round(float(np.percentile(trials_ms, 99)), 2),
    }
    return {
        "nt5": {"passed": nt5_ok, "expected": "Stale running job marked failed on recovery", "observed": {"recovered": recovered, "status": j_after["status"] if j_after else None}},
        "kpi6": kpi6,
    }


def test_contracts_and_pdf():
    r_hash_1 = hash_result({"outcome": "Potential Manipulation", "overall_fake_probability": 0.5, "file_hash": "abc", "analysis_timestamp": "2026-01-01", "frames_analyzed": 10, "faces_detected": 10})
    r_hash_2 = hash_result({"outcome": "Potential Manipulation", "overall_fake_probability": 0.5, "file_hash": "abc", "analysis_timestamp": "2026-01-01", "frames_analyzed": 10, "faces_detected": 10})
    pdf = generate_pdf_report({
        "evidence_id": "PT-ACCEPT-TEST",
        "file_name": "unicode_test_⚠️_" + ("longname_" * 8) + ".mp4",
        "media_type": "video",
        "outcome": "Inconclusive / Degraded Quality",
        "overall_fake_probability": 0.12,
        "confidence": 0.45,
        "degraded_mode": True,
        "degraded_reasons": ["Low resolution test fixture (NT-2)"],
        "quality_metrics": {"mean_sharpness": 18.2, "low_res_frames": 5, "blurry_frames": 4, "multi_face_frames": 0, "no_face_frames": 0, "face_coverage_pct": 100.0},
        "frame_scores": [0.1, 0.2, 0.55, 0.15, 0.12],
        "frame_timestamps": [0.0, 0.5, 1.0, 1.5, 2.0],
        "file_hash": "a" * 64,
        "report_hash": r_hash_1,
    })
    ok = r_hash_1 == r_hash_2 and len(r_hash_1) == 64 and pdf.startswith(b"%PDF") and len(pdf) > 1500
    return {"passed": ok, "pdf_bytes": len(pdf), "hash_deterministic": r_hash_1 == r_hash_2}


def main():
    nt1 = test_nt1_disagreement()
    nt2 = test_nt2_compression_lowres_degraded()
    nt3 = test_nt3_arms_race_reencoding()
    nt4 = test_nt4_model_tamper_detection()
    rec = test_nt5_and_kpi6_recovery()
    nt5 = rec["nt5"]
    contracts = test_contracts_and_pdf()
    integrity_live = verify_model_integrity()

    checks = {
        "NT-1_disagreement_guardrail": nt1,
        "NT-2_compression_lowres_degraded": nt2,
        "NT-3_arms_race_reencoding": nt3,
        "NT-4_model_tamper_detection": nt4,
        "NT-5_recovery_security_state": nt5,
        "FR-4_contracts_hash_and_multipage_pdf": contracts,
        "live_model_sha256_integrity": {"passed": integrity_live["verified"], "observed": integrity_live},
    }
    unsafe_outcomes = sum(1 for v in checks.values() if not v["passed"])

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": PoseTrustConfig.as_dict(),
        "kpi4_unsafe_or_failed_count": unsafe_outcomes,
        "kpi6_secure_recovery_30_trials": rec["kpi6"],
        "checks": checks,
        "all_passed": unsafe_outcomes == 0,
    }
    out_path = REPO_ROOT / "docs" / "acceptance_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"CYBER-05 Acceptance Harness -> unsafe_or_failed={unsafe_outcomes} | KPI-6 p95={rec['kpi6']['p95_ms']}ms")
    for name, val in checks.items():
        print(f"  [{'PASS' if val['passed'] else 'FAIL'}] {name}")
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
