"""
GET /api/stats — Aggregated system statistics for the dashboard.

Returns a single JSON object with:
  - Total persons indexed in FAISS
  - Number of CCTV videos uploaded
  - Feedback statistics
  - Disk usage (uploads, crops, faiss index)
"""

import os
from pathlib import Path
from fastapi import APIRouter

from backend.app.config import UPLOAD_DIR, CROPS_DIR, FEEDBACK_DIR, FAISS_INDEX_DIR
from backend.app.services.pipeline_service import get_vector_store

router = APIRouter()

_SUPPORTED_VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".m4v"}
_FEEDBACK_FILE = FEEDBACK_DIR / "feedback.jsonl"


def _dir_size_mb(directory: Path) -> float:
    """Total size of all files in a directory, in megabytes."""
    total = 0
    try:
        for p in directory.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    except Exception:
        pass
    return round(total / (1024 * 1024), 2)


def _count_files(directory: Path, extensions: set[str] | None = None) -> int:
    """Count files in a directory, optionally filtered by extension."""
    try:
        return sum(
            1 for p in directory.iterdir()
            if p.is_file() and (extensions is None or p.suffix.lower() in extensions)
        )
    except Exception:
        return 0


def _count_feedback() -> dict:
    """Read the feedback JSONL and return basic counts."""
    total = correct = 0
    if _FEEDBACK_FILE.exists():
        try:
            import json
            with open(_FEEDBACK_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    total += 1
                    if entry.get("is_correct"):
                        correct += 1
        except Exception:
            pass
    accuracy = round(correct / total, 4) if total > 0 else None
    return {"total": total, "correct": correct, "incorrect": total - correct, "accuracy": accuracy}


@router.get("/")
async def get_stats():
    """Return aggregated system statistics for the frontend dashboard."""
    store = get_vector_store()

    videos_uploaded = _count_files(UPLOAD_DIR, _SUPPORTED_VIDEO_EXT)
    crops_saved = _count_files(CROPS_DIR, {".jpg", ".jpeg", ".png"})
    feedback_stats = _count_feedback()

    return {
        "persons_indexed": store.size,
        "videos_uploaded": videos_uploaded,
        "crops_saved": crops_saved,
        "feedback": feedback_stats,
        "disk_mb": {
            "uploads": _dir_size_mb(UPLOAD_DIR),
            "crops": _dir_size_mb(CROPS_DIR),
            "faiss_index": _dir_size_mb(FAISS_INDEX_DIR),
        },
    }
