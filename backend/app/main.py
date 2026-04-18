import sys
import os

# Ensure project root is on path so ml.* and backend.* imports work
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.config import CROPS_DIR
from backend.app.api import ingest, search, feedback, retrain, stats

app = FastAPI(
    title="Person Re-Identification API",
    description="CCTV surveillance person search system",
    version="1.0.0",
)

# ── CORS ──────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files — serve saved person crop images ─────
app.mount("/api/crops", StaticFiles(directory=str(CROPS_DIR)), name="crops")

# ── Routers ───────────────────────────────────────────
app.include_router(ingest.router, prefix="/api/ingest", tags=["Ingest"])
app.include_router(search.router, prefix="/api/search", tags=["Search"])
app.include_router(feedback.router, prefix="/api/feedback", tags=["Feedback"])
app.include_router(retrain.router, prefix="/api/retrain", tags=["Retrain"])
app.include_router(stats.router, prefix="/api/stats", tags=["Stats"])


@app.get("/")
def health():
    return {"status": "running", "service": "Person Re-ID API"}
