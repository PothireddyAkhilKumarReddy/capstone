"""
PoseTrust — SQLite Evidence Registry & Analysis Persistence
Tracks uploaded evidence, SHA-256 duplicate checks, background jobs, and results.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

STORAGE_DIR = Path(__file__).resolve().parent.parent / "storage"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = STORAGE_DIR / "posetrust.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db() -> None:
    """Create tables if they do not exist."""
    conn = get_connection()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS evidence_records (
                evidence_id TEXT PRIMARY KEY,
                file_name TEXT NOT NULL,
                media_type TEXT NOT NULL,
                file_ext TEXT NOT NULL,
                file_size_mb REAL NOT NULL,
                sha256_hash TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                is_duplicate INTEGER DEFAULT 0,
                duplicate_of TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analysis_results (
                evidence_id TEXT PRIMARY KEY,
                outcome TEXT NOT NULL,
                overall_score REAL NOT NULL,
                confidence REAL NOT NULL,
                visual_score REAL,
                spectral_score REAL,
                pose_score REAL,
                audio_score REAL,
                faces_detected INTEGER DEFAULT 0,
                frames_analyzed INTEGER DEFAULT 0,
                analysis_time_seconds REAL DEFAULT 0.0,
                result_json TEXT NOT NULL,
                report_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (evidence_id) REFERENCES evidence_records(evidence_id)
            );

            CREATE TABLE IF NOT EXISTS analysis_jobs (
                job_id TEXT PRIMARY KEY,
                evidence_id TEXT NOT NULL,
                status TEXT NOT NULL,
                progress INTEGER DEFAULT 0,
                stage TEXT NOT NULL,
                message TEXT,
                error TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_evidence_sha256 ON evidence_records(sha256_hash);
            """
        )
        conn.commit()
    finally:
        conn.close()


def find_by_sha256(sha256_hash: str) -> Optional[Dict[str, Any]]:
    """Find the earliest registered evidence record with matching SHA-256."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM evidence_records WHERE sha256_hash = ? ORDER BY created_at ASC LIMIT 1",
            (sha256_hash,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def register_evidence(
    evidence_id: str,
    file_name: str,
    media_type: str,
    file_ext: str,
    file_size_mb: float,
    sha256_hash: str,
    stored_path: str,
    is_duplicate: bool = False,
    duplicate_of: Optional[str] = None,
) -> Dict[str, Any]:
    created_at = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO evidence_records (
                evidence_id, file_name, media_type, file_ext, file_size_mb,
                sha256_hash, stored_path, is_duplicate, duplicate_of, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evidence_id,
                file_name,
                media_type,
                file_ext,
                file_size_mb,
                sha256_hash,
                stored_path,
                1 if is_duplicate else 0,
                duplicate_of,
                created_at,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return get_evidence(evidence_id)


def get_evidence(evidence_id: str) -> Optional[Dict[str, Any]]:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM evidence_records WHERE evidence_id = ?", (evidence_id,)
        ).fetchone()
        if not row:
            return None
        rec = dict(row)
        rec["is_duplicate"] = bool(rec.get("is_duplicate"))
        return rec
    finally:
        conn.close()


def upsert_job(
    job_id: str,
    evidence_id: str,
    status: str,
    progress: int,
    stage: str,
    message: str = "",
    error: Optional[str] = None,
) -> None:
    updated_at = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO analysis_jobs (job_id, evidence_id, status, progress, stage, message, error, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                status = excluded.status,
                progress = excluded.progress,
                stage = excluded.stage,
                message = excluded.message,
                error = excluded.error,
                updated_at = excluded.updated_at
            """,
            (job_id, evidence_id, status, progress, stage, message, error, updated_at),
        )
        conn.commit()
    finally:
        conn.close()


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def save_analysis_result(evidence_id: str, result: Dict[str, Any], report_hash: str) -> None:
    created_at = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    modalities = result.get("modality_scores", {})
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO analysis_results (
                evidence_id, outcome, overall_score, confidence,
                visual_score, spectral_score, pose_score, audio_score,
                faces_detected, frames_analyzed, analysis_time_seconds,
                result_json, report_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(evidence_id) DO UPDATE SET
                outcome = excluded.outcome,
                overall_score = excluded.overall_score,
                confidence = excluded.confidence,
                visual_score = excluded.visual_score,
                spectral_score = excluded.spectral_score,
                pose_score = excluded.pose_score,
                audio_score = excluded.audio_score,
                faces_detected = excluded.faces_detected,
                frames_analyzed = excluded.frames_analyzed,
                analysis_time_seconds = excluded.analysis_time_seconds,
                result_json = excluded.result_json,
                report_hash = excluded.report_hash,
                created_at = excluded.created_at
            """,
            (
                evidence_id,
                result.get("outcome", "Insufficient Evidence"),
                float(result.get("overall_fake_probability", 0.0)),
                float(result.get("confidence", 0.0)),
                modalities.get("visual"),
                modalities.get("spectral"),
                modalities.get("pose"),
                modalities.get("audio"),
                int(result.get("faces_detected", 0)),
                int(result.get("frames_analyzed", 0)),
                float(result.get("analysis_time_seconds", 0.0)),
                json.dumps(result),
                report_hash,
                created_at,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def get_analysis_result(evidence_id: str) -> Optional[Dict[str, Any]]:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM analysis_results WHERE evidence_id = ?", (evidence_id,)
        ).fetchone()
        if not row:
            return None
        data = json.loads(row["result_json"])
        data["report_hash"] = row["report_hash"]
        return data
    finally:
        conn.close()


def list_history(limit: int = 50) -> List[Dict[str, Any]]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT
                e.evidence_id, e.file_name, e.media_type, e.file_size_mb,
                e.sha256_hash, e.is_duplicate, e.duplicate_of, e.created_at,
                r.outcome, r.overall_score, r.confidence,
                r.visual_score, r.spectral_score, r.pose_score, r.audio_score,
                r.faces_detected, r.frames_analyzed, r.analysis_time_seconds, r.report_hash
            FROM evidence_records e
            LEFT JOIN analysis_results r ON e.evidence_id = r.evidence_id
            ORDER BY e.created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [{**dict(r), "is_duplicate": bool(r["is_duplicate"])} for r in rows]
    finally:
        conn.close()


def recover_stale_jobs() -> int:
    """Mark any jobs left queued/running from a previous crash/restart as failed."""
    updated_at = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    conn = get_connection()
    try:
        cur = conn.execute(
            """
            UPDATE analysis_jobs
            SET status = 'failed',
                stage = 'error',
                message = 'Interrupted by server restart',
                error = 'Analysis was interrupted by a server restart. Please re-run.',
                updated_at = ?
            WHERE status IN ('queued', 'running')
            """,
            (updated_at,),
        )
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def delete_evidence(evidence_id: str) -> bool:
    conn = get_connection()
    try:
        conn.execute("DELETE FROM analysis_results WHERE evidence_id = ?", (evidence_id,))
        conn.execute("DELETE FROM analysis_jobs WHERE evidence_id = ?", (evidence_id,))
        cur = conn.execute("DELETE FROM evidence_records WHERE evidence_id = ?", (evidence_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()
