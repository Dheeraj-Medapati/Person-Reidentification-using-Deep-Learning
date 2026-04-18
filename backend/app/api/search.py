"""POST /api/search  —  Query by person image, find matches in the DB."""

import os
import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, File, Query, HTTPException

from backend.app.config import TOP_K, QUERIES_DIR
from backend.app.services.pipeline_service import get_extractor, get_vector_store

router = APIRouter()


@router.post("/")
async def search_person(
    file: UploadFile = File(...),
    k: int = Query(TOP_K, ge=1, le=100),
):
    """
    Upload a face / person image.
    Uses InsightFace (ArcFace) to extract a face embedding, then queries
    the FAISS index for the top-k closest matches.
    Returns timestamp, camera_id, location, crop image path, and similarity
    score for each match.
    """
    contents = await file.read()
    arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # ── Save query image to disk so it's available for retraining ──
    # Use the raw bytes to avoid re-encoding artifacts
    query_save_path = os.path.join(str(QUERIES_DIR), file.filename)
    try:
        with open(query_save_path, "wb") as f:
            f.write(contents)
        print(f"[search] Saved query image: {query_save_path}")
    except Exception as e:
        print(f"[search] Warning: failed to save query image: {e}")

    # ── Extract ArcFace embedding from the query image ──
    extractor = get_extractor()
    query_vec = extractor.extract(image)

    if query_vec is None:
        raise HTTPException(
            status_code=400,
            detail="No face detected in the query image. "
                   "Please upload a clear photo with a visible face.",
        )

    store = get_vector_store()
    results = store.search(query_vec, k=k)

    # Convert crop_path to a URL the frontend can fetch
    for r in results:
        meta = r["metadata"]
        crop_path = meta.get("crop_path", "")
        # The frontend will fetch crops via /api/crops/<filename>
        meta["crop_url"] = f"/api/crops/{os.path.basename(crop_path)}"

    return {
        "status": "success",
        "count": len(results),
        "matches": results,
        "query_filename": file.filename,
    }
