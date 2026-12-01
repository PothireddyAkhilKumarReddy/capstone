"""
PoseTrust — SHA-256 Hashing Utilities
Provides forensic chain-of-custody hashing for input files and analysis results.
"""

import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone


def hash_file(file_path: str) -> str:
    """Compute SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def hash_bytes(data: bytes) -> str:
    """Compute SHA-256 hash of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def hash_result(result: dict) -> str:
    """
    Compute SHA-256 hash of an analysis result for chain-of-custody.
    Only hashes the deterministic fields.
    """
    hashable = {
        "verdict": result.get("outcome") or (
            "Potential Manipulation" if result.get("overall_fake_probability", 0) >= 0.5 else "No Strong Indication"
        ),
        "score": result.get("overall_fake_probability"),
        "file_hash": result.get("file_hash"),
        "timestamp": result.get("analysis_timestamp"),
        "frames_analyzed": result.get("frames_analyzed"),
        "faces_detected": result.get("faces_detected"),
    }
    json_str = json.dumps(hashable, sort_keys=True, default=str)
    return hashlib.sha256(json_str.encode()).hexdigest()


def create_chain_of_custody(
    input_hash: str,
    result_hash: str,
    model_name: str = "EfficientNet-B0",
) -> dict:
    """Create a chain-of-custody record."""
    record = {
        "input_file_hash_sha256": input_hash,
        "analysis_result_hash_sha256": result_hash,
        "model": model_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tool": "PoseTrust v2.0",
    }
    record_str = json.dumps(record, sort_keys=True)
    record["record_hash_sha256"] = hashlib.sha256(record_str.encode()).hexdigest()
    return record
