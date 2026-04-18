import os
from pathlib import Path


# ── Paths ─────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent   # project root
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
CROPS_DIR = BASE_DIR / "data" / "crops"
FEEDBACK_DIR = BASE_DIR / "data" / "feedback"
QUERIES_DIR = BASE_DIR / "data" / "feedback" / "queries"
FAISS_INDEX_DIR = BASE_DIR / "data" / "faiss_index"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CROPS_DIR.mkdir(parents=True, exist_ok=True)
FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
QUERIES_DIR.mkdir(parents=True, exist_ok=True)
FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)

# ── ML settings ──────────────────────────────────────
EMBEDDING_DIM = 512          # ArcFace output dimension (L2-normalised)

# ── Pipeline settings ────────────────────────────────
FRAME_SKIP = 5       # process every Nth frame during ingestion
TOP_K = 30           # default number of search results
