"""
PoseTrust — Structured JSONL Telemetry & Audit Logger
Satisfies CYBER-05 FR-4, NFR-4 (immutable audit evidence), and NFR-6 (operability telemetry).
"""

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

LOGS_DIR = Path(__file__).resolve().parent.parent / "storage" / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
TELEMETRY_PATH = LOGS_DIR / "telemetry.jsonl"
_lock = threading.Lock()


def emit_event(event_type: str, severity: str = "info", payload: Dict[str, Any] = None) -> Dict[str, Any]:
    """Append a structured JSON event line to telemetry.jsonl."""
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "severity": severity,
        "payload": payload or {},
    }
    line = json.dumps(entry, default=str)
    with _lock:
        try:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            with open(TELEMETRY_PATH, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass
    return entry


def read_telemetry_summary(max_recent: int = 20) -> Dict[str, Any]:
    """Summarize telemetry counters and return the most recent events."""
    events: List[Dict[str, Any]] = []
    if TELEMETRY_PATH.exists():
        try:
            with open(TELEMETRY_PATH, "r", encoding="utf-8") as f:
                for raw in f:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        events.append(json.loads(raw))
                    except Exception:
                        continue
        except Exception:
            pass

    counts: Dict[str, int] = {}
    degraded_count = 0
    alert_count = 0
    last_recovery = None

    for ev in events:
        et = ev.get("event_type", "unknown")
        counts[et] = counts.get(et, 0) + 1
        if "degraded" in et or ev.get("payload", {}).get("degraded"):
            degraded_count += 1
        if ev.get("severity") in ("warning", "error", "critical"):
            alert_count += 1
        if et == "recovery_check":
            last_recovery = ev

    return {
        "log_file": str(TELEMETRY_PATH.name),
        "total_events": len(events),
        "degraded_events": degraded_count,
        "alert_events": alert_count,
        "event_counts": counts,
        "last_recovery": last_recovery,
        "recent_events": events[-max_recent:][::-1],
    }
