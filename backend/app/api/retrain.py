"""
POST /api/retrain/start   — Re-index all crops with the current ArcFace model.
GET  /api/retrain/status   — Poll re-indexing status / results.

With ArcFace (ONNX-based), there is no PyTorch fine-tuning loop.
The "retrain" action now re-embeds all existing crops with the current
InsightFace model and rebuilds the FAISS index.  This is useful after:
  - Cleaning up / curating crops in data/crops/
  - Upgrading the InsightFace model pack
  - Resetting the index after quality improvements
"""

import os
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter

from backend.app.config import CROPS_DIR

router = APIRouter()

# ── Shared state (protected by a lock) ────────────────
_lock = threading.Lock()
_status: dict = {
    "state": "idle",        # idle | reindexing | done | error
    "progress": None,
    "result": None,
    "error": None,
    "started_at": None,
    "finished_at": None,
}


def _run_reindexing():
    """Background worker: re-embed all crops and rebuild the FAISS index."""
    global _status
    import time as _t

    try:
        with _lock:
            _status["state"] = "reindexing"
            _status["started_at"] = _t.time()
            _status["error"] = None
            _status["result"] = None

        result = _reindex_all_crops()

        with _lock:
            _status["state"] = "done"
            _status["result"] = result
            _status["finished_at"] = _t.time()

    except Exception as exc:
        with _lock:
            _status["state"] = "error"
            _status["error"] = f"{type(exc).__name__}: {exc}"
            _status["finished_at"] = _t.time()
        traceback.print_exc()


def _reindex_all_crops() -> dict:
    """
    Re-embed every crop image in data/crops/ with the InsightFace model
    and rebuild the FAISS index.
    """
    from backend.app.services.pipeline_service import get_extractor, get_vector_store

    extractor = get_extractor()
    store = get_vector_store()

    # Gather existing metadata (we want to preserve camera_id, location, etc.)
    old_metadata = list(store._metadata)

    # Map crop_path -> metadata for existing entries
    meta_by_crop: dict[str, dict] = {}
    for meta in old_metadata:
        cp = meta.get("crop_path", "")
        if cp:
            meta_by_crop[os.path.basename(cp)] = meta

    # Re-embed all crop files
    crops_dir = Path(str(CROPS_DIR))
    vectors, metas = [], []
    skipped = 0

    for fname in sorted(crops_dir.iterdir()):
        if not fname.is_file() or fname.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            continue
        img = cv2.imread(str(fname))
        if img is None:
            skipped += 1
            continue
        emb = extractor.extract(img)
        if emb is None:
            skipped += 1
            continue
        vectors.append(emb)
        # Use existing metadata if available, otherwise create minimal entry
        existing_meta = meta_by_crop.get(fname.name, {})
        if not existing_meta:
            existing_meta = {"crop_path": str(fname)}
        metas.append(existing_meta)

    # Rebuild the index
    store.rebuild(vectors, metas)
    store.save()

    result = {
        "crops_reindexed": len(vectors),
        "crops_skipped": skipped,
    }
    print(f"[retrain] Re-indexed {len(vectors)} crops, skipped {skipped}")
    return result


# ── Endpoints ─────────────────────────────────────────

@router.post("/start")
async def start_retraining():
    """
    Kick off background re-indexing of all crops with the current ArcFace model.
    Returns immediately with status=started or status=already_running.
    """
    with _lock:
        if _status["state"] == "reindexing":
            return {"status": "already_running", "message": "Re-indexing is already in progress."}

    thread = threading.Thread(target=_run_reindexing, daemon=True)
    thread.start()

    return {
        "status": "started",
        "message": "Re-indexing started in background. Poll /api/retrain/status for progress.",
    }


@router.get("/status")
async def retrain_status():
    """Returns the current re-indexing state and result summary."""
    with _lock:
        duration = None
        if _status["started_at"] and _status["finished_at"]:
            duration = round(_status["finished_at"] - _status["started_at"], 2)
        elif _status["started_at"]:
            duration = round(time.time() - _status["started_at"], 2)

        return {
            "state": _status["state"],
            "result": _status["result"],
            "error": _status["error"],
            "duration_sec": duration,
        }
