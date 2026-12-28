"""
PoseTrust — Zero-Dependency Live API Integration & Contract Tests (CYBER-05 FR-4 / NFR-5)
Tests the running FastAPI server at http://127.0.0.1:8000 without needing pytest/httpx.

Usage:
    python tests/test_api_integration.py
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8000"
REPO = Path(__file__).resolve().parent.parent


def get(path: str):
    with urllib.request.urlopen(BASE + path, timeout=15) as r:
        return r.status, r.read().decode("utf-8"), r.headers


def multipart_upload(filename: str, content: bytes):
    b = "----PTContractTestBoundary912"
    body = (
        f"--{b}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{b}--\r\n".encode("utf-8")
    req = urllib.request.Request(
        BASE + "/api/evidence/upload",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={b}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def delete(path: str):
    req = urllib.request.Request(BASE + path, method="DELETE")
    with urllib.request.urlopen(req, timeout=15) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def main():
    # 1. Health, Models, System Status & Telemetry contracts
    st, raw, hdrs = get("/api/health")
    health = json.loads(raw)
    assert st == 200 and health["version"] == "2.2.0" and "integrity_verified" in health
    assert hdrs.get("access-control-allow-credentials") != "true"
    print("[PASS] GET /api/health contract & CORS")

    st, raw, _ = get("/api/models")
    models = json.loads(raw)
    assert st == 200 and models["primary_checkpoint"]["exists"] is True and len(models["pipeline_models"]) == 12 and models.get("evidence_manifest") is not None
    print("[PASS] GET /api/models returns live checkpoint, evidence_manifest & 12 pipeline models")

    st, raw, _ = get("/api/system/status")
    sys_st = json.loads(raw)
    assert st == 200 and "config" in sys_st and "model_integrity" in sys_st and "telemetry" in sys_st
    print("[PASS] GET /api/system/status contract")

    st, raw, _ = get("/api/telemetry?limit=5")
    tel = json.loads(raw)
    assert st == 200 and "total_events" in tel and isinstance(tel["recent_events"], list)
    print("[PASS] GET /api/telemetry contract")

    # 2. All 6 HTML pages serve 200 cleanly
    for pg in ["/", "/index.html", "/analyze.html", "/results.html", "/history.html", "/benchmarks.html", "/about.html"]:
        st, html, _ = get(pg)
        assert st == 200 and "PoseTrust" in html
    print("[PASS] All 6 frontend pages return HTTP 200")

    # 3. Upload validation & error contracts
    code, err = multipart_upload("malware.exe", b"mz")
    assert code == 400 and "Unsupported" in err.get("detail", ""), (code, err)
    code, err = multipart_upload("empty.jpg", b"")
    assert code == 400 and "empty" in err.get("detail", "").lower(), (code, err)
    print("[PASS] Upload rejects unsupported extension & empty file (HTTP 400)")

    # 4. Unique upload, SHA-256 duplicate detection, fetch & cleanup
    fixture = (REPO / "sample_data" / "sample_face.jpg").read_bytes()
    created = []
    try:
        c1, r1 = multipart_upload("contract_orig.jpg", fixture)
        assert c1 == 200 and len(r1["sha256_hash"]) == 64
        created.append(r1["evidence_id"])

        c2, r2 = multipart_upload("contract_dup.jpg", fixture)
        assert c2 == 200 and r2["is_duplicate"] is True and r2["sha256_hash"] == r1["sha256_hash"]
        created.append(r2["evidence_id"])

        st, raw, _ = get(f"/api/evidence/{r1['evidence_id']}")
        assert st == 200 and json.loads(raw)["evidence_id"] == r1["evidence_id"]
        print("[PASS] Upload + SHA-256 duplicate detection + evidence lookup")
    finally:
        for eid in created:
            delete(f"/api/history/{eid}")
    print("[PASS] Cleaned up test evidence records")

    # 5. Missing IDs return 404 cleanly
    for bad in ["/api/evidence/PT-DOES-NOT-EXIST", "/api/results/PT-DOES-NOT-EXIST", "/api/jobs/JOB-NONE"]:
        try:
            get(bad)
            raise AssertionError(f"Expected 404 for {bad}")
        except urllib.error.HTTPError as e:
            assert e.code == 404
    print("[PASS] Missing IDs cleanly return HTTP 404")

    print("\nALL API INTEGRATION & CONTRACT TESTS PASSED!")


if __name__ == "__main__":
    main()
