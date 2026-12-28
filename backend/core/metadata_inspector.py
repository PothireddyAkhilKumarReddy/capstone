"""
PoseTrust — Supporting Image/Video Metadata & C2PA/AI Marker Inspector
Extracts safe non-executable container/EXIF metadata using Pillow (already installed).
Always treated as SUPPORTING metadata only — social platforms routinely strip EXIF tags.
"""

from pathlib import Path
from typing import Any, Dict, List
from PIL import ExifTags, Image

_AI_KEYWORDS = (
    "gemini",
    "imagen",
    "synthid",
    "midjourney",
    "stable diffusion",
    "sdxl",
    "dall-e",
    "dalle",
    "firefly",
    "comfyui",
    "automatic1111",
    "invokeai",
    "leonardo",
    "runway",
    "c2pa",
    "trainedalgorithmicmedia",
    "ai generated",
    "ai-generated",
)


def inspect_media_metadata(file_path: str, is_video: bool) -> Dict[str, Any]:
    """Return safe EXIF / container / AI-marker summary without crashing on stripped files."""
    p = Path(file_path)
    result: Dict[str, Any] = {
        "available": False,
        "format": p.suffix.lstrip(".").upper() or "UNKNOWN",
        "size_bytes": p.stat().st_size if p.exists() else 0,
        "camera_make": None,
        "camera_model": None,
        "software": None,
        "datetime_original": None,
        "has_exif": False,
        "has_c2pa_marker": False,
        "ai_marker_hits": [],
        "raw_tags": {},
        "note": "Supporting metadata only; messaging/social apps routinely strip EXIF and provenance headers.",
    }

    if not p.exists():
        return result

    # Quick bounded header/tail byte scan for C2PA / JUMBF / SynthID / generator signatures
    try:
        file_size = p.stat().st_size
        with open(p, "rb") as f:
            head = f.read(262_144)
            tail = b""
            if file_size > 262_144:
                f.seek(max(0, file_size - 131_072))
                tail = f.read(131_072)
        blob_low = (head + tail).decode("latin-1", errors="ignore").lower()
        hits: List[str] = [kw for kw in _AI_KEYWORDS if kw in blob_low]
        if ("jumb" in blob_low and "c2pa" in blob_low) or any(
            sig in blob_low for sig in ("urn:c2pa", "c2pa.", "c2pa_", "c2pa manifest")
        ):
            result["has_c2pa_marker"] = True
        if hits:
            result["ai_marker_hits"] = hits[:8]
            result["available"] = True
    except Exception:
        pass

    if is_video:
        if result["has_c2pa_marker"] or result["ai_marker_hits"]:
            result["available"] = True
        return result

    try:
        with Image.open(p) as img:
            result["format"] = str(img.format or result["format"]).upper()
            info_text = " ".join(
                f"{k}: {v}"
                for k, v in (img.info or {}).items()
                if isinstance(v, (str, bytes)) and len(str(v)) < 4000
            )
            info_low = info_text.lower()
            extra_hits = [kw for kw in _AI_KEYWORDS if kw in info_low and kw not in result["ai_marker_hits"]]
            if extra_hits:
                result["ai_marker_hits"].extend(extra_hits)
                result["ai_marker_hits"] = result["ai_marker_hits"][:8]
                result["available"] = True

            for key in ("Software", "software", "parameters", "Comment", "Description", "Author"):
                val = (img.info or {}).get(key)
                if val and isinstance(val, str):
                    result["raw_tags"][key] = val[:160]
                    if key.lower() == "software" and not result["software"]:
                        result["software"] = val[:120]

            exif = img.getexif()
            if exif and len(exif) > 0:
                result["has_exif"] = True
                result["available"] = True
                tag_map = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
                for dst, src_key in [
                    ("camera_make", "Make"),
                    ("camera_model", "Model"),
                    ("software", "Software"),
                    ("datetime_original", "DateTimeOriginal"),
                ]:
                    val = tag_map.get(src_key)
                    if val is not None and not result.get(dst):
                        result[dst] = str(val).strip()[:120]
                for safe_k in ("Make", "Model", "Software", "DateTime", "DateTimeOriginal", "Orientation", "ColorSpace"):
                    if safe_k in tag_map and safe_k not in result["raw_tags"]:
                        result["raw_tags"][safe_k] = str(tag_map[safe_k]).strip()[:120]
    except Exception:
        pass

    return result
