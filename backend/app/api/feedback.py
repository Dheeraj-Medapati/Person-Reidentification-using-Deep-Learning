"""POST /api/feedback  —  Thumbs up/down on search results for retraining."""

import json
import os
from datetime import datetime
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.app.config import FEEDBACK_DIR

router = APIRouter()


class FeedbackPayload(BaseModel):
    result_id: int          # the FAISS index id of the result
    query_filename: str     # the original query image name
    crop_filename: str      # the matched crop filename
    is_correct: bool        # True = thumbs up, False = thumbs down


# In-memory feedback log (also persisted to disk as JSONL)
feedback_log: list[dict] = []

FEEDBACK_FILE = os.path.join(str(FEEDBACK_DIR), "feedback.jsonl")


@router.post("/")
async def submit_feedback(payload: FeedbackPayload):
    """
    Records user feedback (correct / incorrect match).
    This data can later be used to fine-tune the YOLO and ReID models.
    """
    entry = {
        "result_id": payload.result_id,
        "query_filename": payload.query_filename,
        "crop_filename": payload.crop_filename,
        "is_correct": payload.is_correct,
        "timestamp": datetime.now().isoformat(),
    }

    feedback_log.append(entry)

    # Persist to disk as JSONL
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    return {
        "status": "recorded",
        "total_feedback": len(feedback_log),
        "entry": entry,
    }


@router.get("/stats")
async def feedback_stats():
    """Returns summary statistics of the feedback collected so far."""
    total = len(feedback_log)
    correct = sum(1 for e in feedback_log if e["is_correct"])
    incorrect = total - correct
    return {
        "total": total,
        "correct": correct,
        "incorrect": incorrect,
        "accuracy": round(correct / total, 4) if total > 0 else None,
    }
