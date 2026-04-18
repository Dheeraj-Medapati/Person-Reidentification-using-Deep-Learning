"""
ReID evaluation utilities.

Computes standard person re-identification metrics:
  - Rank-1, Rank-5, Rank-10 accuracy
  - Mean Average Precision (mAP)

These metrics are consistent with the Market-1501 / MSMT17 evaluation protocol.

Usage:
    from ml.training.evaluate import evaluate_reid

    metrics = evaluate_reid(query_features, query_labels,
                            gallery_features, gallery_labels)
    print(metrics)
    # {'rank1': 0.92, 'rank5': 0.97, 'rank10': 0.99, 'mAP': 0.85}
"""

from __future__ import annotations

import numpy as np


def _average_precision(binary_hits: np.ndarray) -> float:
    """Compute AP from a binary relevance array (1=match, 0=no match)."""
    n_relevant = binary_hits.sum()
    if n_relevant == 0:
        return 0.0

    precisions = []
    cumulative = 0
    for rank, hit in enumerate(binary_hits, start=1):
        if hit:
            cumulative += 1
            precisions.append(cumulative / rank)

    return float(np.mean(precisions)) if precisions else 0.0


def evaluate_reid(
    query_features: np.ndarray,
    query_labels: np.ndarray,
    gallery_features: np.ndarray,
    gallery_labels: np.ndarray,
    top_k: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """
    Evaluate person re-identification using Rank-k accuracy and mAP.

    Args:
        query_features:   (Q, D) float32 array of query embeddings.
        query_labels:     (Q,)   int array of query person IDs.
        gallery_features: (G, D) float32 array of gallery embeddings.
        gallery_labels:   (G,)   int array of gallery person IDs.
        top_k:            Tuple of k values for Rank-k computation.

    Returns:
        dict with keys "rank{k}" for each k in `top_k`, plus "mAP".
    """
    query_features = np.asarray(query_features, dtype=np.float32)
    gallery_features = np.asarray(gallery_features, dtype=np.float32)
    query_labels = np.asarray(query_labels)
    gallery_labels = np.asarray(gallery_labels)

    # Normalise embeddings so inner product == cosine similarity
    q_norms = np.linalg.norm(query_features, axis=1, keepdims=True) + 1e-12
    g_norms = np.linalg.norm(gallery_features, axis=1, keepdims=True) + 1e-12
    query_features = query_features / q_norms
    gallery_features = gallery_features / g_norms

    # Distance matrix: (Q, G)  — cosine distance = 1 - inner product
    sim_matrix = query_features @ gallery_features.T   # (Q, G)
    dist_matrix = 1.0 - sim_matrix

    max_k = max(top_k)
    rank_hits: dict[int, int] = {k: 0 for k in top_k}
    ap_scores: list[float] = []

    num_queries = len(query_labels)

    for q_idx in range(num_queries):
        q_label = query_labels[q_idx]
        distances = dist_matrix[q_idx]

        # Sort gallery by ascending distance
        sorted_indices = np.argsort(distances)
        sorted_labels = gallery_labels[sorted_indices]

        # Binary hit array: 1 if same identity, 0 otherwise
        hits = (sorted_labels == q_label).astype(int)

        # Rank-k accuracy
        for k in top_k:
            if hits[:k].any():
                rank_hits[k] += 1

        # mAP: AP over the full ranked list
        ap_scores.append(_average_precision(hits))

    metrics: dict[str, float] = {}
    for k in top_k:
        metrics[f"rank{k}"] = round(rank_hits[k] / num_queries, 4)

    metrics["mAP"] = round(float(np.mean(ap_scores)), 4)
    return metrics


def print_metrics(metrics: dict[str, float], prefix: str = "") -> None:
    """Pretty-print evaluation metrics."""
    lines = []
    for key, val in sorted(metrics.items()):
        lines.append(f"  {key:<10s}: {val:.4f} ({val * 100:.2f}%)")
    header = f"{prefix} Evaluation Results" if prefix else "Evaluation Results"
    print(f"\n{'='*40}")
    print(header)
    print("=" * 40)
    print("\n".join(lines))
    print("=" * 40 + "\n")
