"""
Singleton manager that lazily loads the ML pipeline and holds the FAISS store
in memory for the lifetime of the server process.

On first access, attempts to load a persisted FAISS index from disk.
After each video ingestion, the index is saved back to disk.
"""

import sys, os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from ml.inference.pipeline import IngestionPipeline
from ml.inference.face_reid import InsightFaceExtractor
from ml.models.embeddings.faiss_index import FaissVectorStore
from backend.app.config import CROPS_DIR, FRAME_SKIP, FAISS_INDEX_DIR, EMBEDDING_DIM

_pipeline: IngestionPipeline | None = None
_extractor: InsightFaceExtractor | None = None
_store: FaissVectorStore | None = None


def get_vector_store() -> FaissVectorStore:
    global _store
    if _store is None:
        _store = FaissVectorStore(
            dimension=EMBEDDING_DIM,
            persist_dir=str(FAISS_INDEX_DIR),
        )
        # Try to load a previously saved index from disk
        _store.load()
    return _store


def get_pipeline() -> IngestionPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = IngestionPipeline(
            crops_dir=str(CROPS_DIR),
            frame_skip=FRAME_SKIP,
            vector_store=get_vector_store(),
        )
    return _pipeline


def get_extractor() -> InsightFaceExtractor:
    """Standalone extractor for query-time feature extraction."""
    global _extractor
    if _extractor is None:
        pipe = get_pipeline()       # ensures models are loaded
        _extractor = pipe.extractor  # reuse the same model
    return _extractor
