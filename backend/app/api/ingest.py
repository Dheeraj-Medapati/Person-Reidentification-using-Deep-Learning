"""
POST /api/ingest/        — Upload + start background processing of a CCTV video.
GET  /api/ingest/status/{job_id} — Poll progress of a specific ingestion job.
GET  /api/ingest/jobs     — List all active and completed ingestion jobs.

Ingestion runs in a background thread so that search queries remain
responsive throughout.  The FAISS store is thread-safe (RLock-protected),
so searches can read the index concurrently while new vectors are added.
"""

import os
import shutil
import threading
import time
import traceback
import uuid
from fastapi import APIRouter, UploadFile, File, Form, HTTPException

from backend.app.config import UPLOAD_DIR
from backend.app.services.pipeline_service import get_pipeline, get_vector_store

router = APIRouter()

# ── Job tracking ──────────────────────────────────────
_jobs_lock = threading.Lock()
_jobs: dict[str, dict] = {}
# Each job: {
#   "job_id": str,
#   "state": "queued" | "processing" | "done" | "error",
#   "video": str,
#   "camera_id": str,
#   "location": str,
#   "started_at": float | None,
#   "finished_at": float | None,
#   "result": dict | None,
#   "error": str | None,
# }


def _run_ingestion(job_id: str, video_path: str, camera_id: str, location: str):
    """Background worker: runs the full ingestion pipeline for one video."""
    try:
        with _jobs_lock:
            _jobs[job_id]["state"] = "processing"
            _jobs[job_id]["started_at"] = time.time()

        pipeline = get_pipeline()
        summary = pipeline.ingest_video(
            video_path=video_path,
            camera_id=camera_id,
            location=location,
        )

        # Persist the FAISS index to disk after processing
        store = get_vector_store()
        store.save()

        with _jobs_lock:
            _jobs[job_id]["state"] = "done"
            _jobs[job_id]["result"] = {
                "status": "success",
                "video": os.path.basename(video_path),
                "camera_id": camera_id,
                "location": location,
                "total_indexed": store.size,
                **summary,
            }
            _jobs[job_id]["finished_at"] = time.time()

    except Exception as exc:
        traceback.print_exc()
        with _jobs_lock:
            _jobs[job_id]["state"] = "error"
            _jobs[job_id]["error"] = f"{type(exc).__name__}: {exc}"
            _jobs[job_id]["finished_at"] = time.time()


@router.post("/")
async def ingest_video(
    file: UploadFile = File(...),
    camera_id: str = Form(...),
    location: str = Form(...),
):
    """
    Accepts a video file along with camera_id and location.
    Saves it to disk and spawns a background thread for processing.
    Returns immediately with a job_id so the client can poll status.
    """
    # Save uploaded video to disk (fast — stays synchronous)
    dest = os.path.join(str(UPLOAD_DIR), file.filename)
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Create a job entry
    job_id = str(uuid.uuid4())[:8]
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "state": "queued",
            "video": file.filename,
            "camera_id": camera_id,
            "location": location,
            "started_at": None,
            "finished_at": None,
            "result": None,
            "error": None,
        }

    # Spawn background thread
    thread = threading.Thread(
        target=_run_ingestion,
        args=(job_id, dest, camera_id, location),
        daemon=True,
    )
    thread.start()

    return {
        "status": "processing",
        "job_id": job_id,
        "video": file.filename,
        "camera_id": camera_id,
        "location": location,
        "message": "Video saved. Processing started in background. Poll /api/ingest/status/{job_id} for progress.",
    }


@router.get("/status/{job_id}")
async def ingest_status(job_id: str):
    """Returns the current state and result of a specific ingestion job."""
    with _jobs_lock:
        job = _jobs.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    duration = None
    if job["started_at"] and job["finished_at"]:
        duration = round(job["finished_at"] - job["started_at"], 2)
    elif job["started_at"]:
        duration = round(time.time() - job["started_at"], 2)

    # Include current index size so the frontend can show live progress
    store = get_vector_store()

    return {
        "job_id": job_id,
        "state": job["state"],
        "video": job["video"],
        "camera_id": job["camera_id"],
        "location": job["location"],
        "duration_sec": duration,
        "result": job["result"],
        "error": job["error"],
        "total_indexed": store.size,
    }


@router.get("/jobs")
async def list_jobs():
    """Returns all tracked ingestion jobs (active and completed)."""
    with _jobs_lock:
        jobs_list = list(_jobs.values())
    return {"jobs": jobs_list}
