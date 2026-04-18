"""
Cosine and L2 similarity utilities for ReID embedding comparison.

All vectors produced by the ReID pipeline are L2-normalised, so:
    cosine_similarity(a, b)  ≡  inner_product(a, b)
    cosine_distance(a, b)    ≡  1 - inner_product(a, b)

FAISS IndexFlatIP already computes the inner product during search, so these
helpers are here for ad-hoc comparisons in scripts and unit tests.
"""

from __future__ import annotations

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity between two vectors.

    If both vectors are already L2-normalised (as produced by OSNet /
    ReIDExtractor), this is equivalent to a simple dot product.

    Returns a value in [-1, 1].  Higher = more similar.
    """
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return float(np.dot(a, b) / (norm_a * norm_b))


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine *distance* = 1 - cosine_similarity.

    Returns a value in [0, 2].  Lower = more similar.
    """
    return 1.0 - cosine_similarity(a, b)


def l2_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Euclidean (L2) distance between two embedding vectors.

    For L2-normalised vectors the range is [0, 2], where 0 = identical.
    """
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    return float(np.linalg.norm(a - b))


def batch_cosine_similarity(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between one query and a whole gallery matrix.

    Args:
        query:   1-D array of shape (D,)
        gallery: 2-D array of shape (N, D)

    Returns:
        1-D float32 array of shape (N,) with similarity scores.
    """
    q = np.asarray(query, dtype=np.float32).ravel()
    g = np.asarray(gallery, dtype=np.float32)

    q_norm = q / (np.linalg.norm(q) + 1e-12)
    g_norms = np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
    g_normed = g / g_norms

    return g_normed @ q_norm


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Return the indices of the *k* highest scores (descending order)."""
    k = min(k, len(scores))
    return np.argsort(scores)[::-1][:k]


def is_match(similarity: float, threshold: float = 0.7) -> bool:
    """
    Simple threshold-based match decision.

    The recommended threshold for OSNet-x1.0 on L2-normalised vectors is ≈ 0.7
    (inner product / cosine similarity).  Adjust based on empirical evaluation.
    """
    return similarity >= threshold
