"""
FAISS-backed vector store with disk persistence and thread safety.

Each vector is stored alongside metadata (camera_id, location, timestamp, etc.).
Uses Inner Product on L2-normalised vectors ≡ cosine similarity.

Thread safety:
  - All mutating operations (add, rebuild, clear, save, load) acquire an
    exclusive write lock.
  - search() also acquires the lock to prevent reading during a concurrent
    mutation.  The lock is an RLock so nested calls within the same thread
    (e.g. save() called inside rebuild()) work correctly.

Persistence:
  - FAISS index saved to  data/faiss_index/index.faiss
  - Metadata saved to     data/faiss_index/metadata.pkl
"""

import os
import pickle
import threading
from pathlib import Path

import faiss
import numpy as np


class FaissVectorStore:
    """
    FAISS-backed in-memory vector store with optional disk persistence.
    Each vector is stored alongside metadata (camera_id, location, timestamp, crop path, etc.).
    Uses Inner Product on L2-normalised vectors ≡ cosine similarity.

    All public methods are thread-safe.
    """

    def __init__(self, dimension: int = 512, persist_dir: str | None = None):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self._metadata: list[dict] = []  # parallel list, index-aligned
        self._lock = threading.RLock()

        self._persist_dir: Path | None = None
        if persist_dir:
            self._persist_dir = Path(persist_dir)
            self._persist_dir.mkdir(parents=True, exist_ok=True)

    @property
    def size(self) -> int:
        return self.index.ntotal

    @property
    def _index_path(self) -> Path | None:
        return self._persist_dir / "index.faiss" if self._persist_dir else None

    @property
    def _meta_path(self) -> Path | None:
        return self._persist_dir / "metadata.pkl" if self._persist_dir else None

    def add(self, vector: np.ndarray, meta: dict) -> int:
        """Add one vector + metadata.  Returns the assigned integer id."""
        vec = np.array([vector], dtype=np.float32)
        with self._lock:
            self.index.add(vec)
            idx = len(self._metadata)
            self._metadata.append(meta)
        return idx

    def search(self, query: np.ndarray, k: int = 10) -> list[dict]:
        """
        Returns top-k matches as list of dicts:
        {"id": int, "score": float, "metadata": dict}
        """
        with self._lock:
            if self.index.ntotal == 0 or query is None:
                return []
            q = np.array([query], dtype=np.float32)
            scores, idxs = self.index.search(q, min(k, self.index.ntotal))
            results = []
            for score, idx in zip(scores[0], idxs[0]):
                if idx == -1:
                    continue
                results.append({
                    "id": int(idx),
                    "score": float(score),
                    "metadata": self._metadata[int(idx)],
                })
        return results

    def save(self):
        """Persist the FAISS index and metadata to disk."""
        if self._persist_dir is None:
            print("[FAISS] No persist_dir configured — skipping save")
            return

        with self._lock:
            faiss.write_index(self.index, str(self._index_path))
            with open(str(self._meta_path), "wb") as f:
                pickle.dump(self._metadata, f)
            print(f"[FAISS] Saved {self.index.ntotal} vectors to {self._persist_dir}")

    def load(self) -> bool:
        """Load a previously persisted FAISS index from disk. Returns True if loaded."""
        if self._persist_dir is None:
            return False
        if not self._index_path.exists() or not self._meta_path.exists():
            print("[FAISS] No persisted index found — starting fresh")
            return False

        with self._lock:
            self.index = faiss.read_index(str(self._index_path))
            with open(str(self._meta_path), "rb") as f:
                self._metadata = pickle.load(f)
            print(f"[FAISS] Loaded {self.index.ntotal} vectors from {self._persist_dir}")
        return True

    def clear(self):
        """Wipe the index (in-memory and on disk)."""
        with self._lock:
            self.index = faiss.IndexFlatIP(self.dimension)
            self._metadata = []
            if self._persist_dir:
                for p in [self._index_path, self._meta_path]:
                    if p and p.exists():
                        p.unlink()
            print("[FAISS] Index cleared")

    def rebuild(self, vectors: list[np.ndarray], metas: list[dict]):
        """Replace the entire index with new vectors + metadata (e.g. after retraining)."""
        with self._lock:
            self.index = faiss.IndexFlatIP(self.dimension)
            self._metadata = []
            if vectors:
                mat = np.array(vectors, dtype=np.float32)
                self.index.add(mat)
                self._metadata = list(metas)
            print(f"[FAISS] Rebuilt index with {self.index.ntotal} vectors")
