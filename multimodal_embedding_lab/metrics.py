"""Retrieval metrics and embedding-geometry metrics.

Retrieval: given a cosine similarity matrix ``sim`` where entry
``(i, j)`` scores image i against text j and the true pair is the
diagonal, image->text retrieval ranks each row, text->image ranks
each column. Rank of the true item is 1 + #{negatives scoring
strictly higher} (ties do not push the true item down).

Geometry (Wang & Isola, 2020): for L2-normalised embeddings,
  alignment  = mean_i ||u_i - v_i||^2          (lower = pairs closer)
  uniformity = log mean_{i<j} exp(-2||a_i-a_j||^2)
               averaged over the two modalities (lower = more spread
               out on the hypersphere; -inf would be perfectly uniform
               in the limit, values near 0 mean collapse).
"""

from __future__ import annotations

import numpy as np

DEFAULT_KS = (1, 5, 10)


def ranks_of_true(sim: np.ndarray, direction: str) -> np.ndarray:
    """1-based rank of the diagonal (true pair) for every query."""
    if direction == "image_to_text":
        mat = sim
    elif direction == "text_to_image":
        mat = sim.T
    else:
        raise ValueError(f"unknown direction: {direction!r}")
    diag = np.diag(mat)[:, None]
    # Strictly-greater negatives outrank the true item; the diagonal
    # entry itself is never strictly greater than itself.
    return 1 + np.sum(mat > diag, axis=1)


def retrieval_metrics(sim: np.ndarray, ks=DEFAULT_KS) -> dict:
    """Recall@K + median/mean rank for both retrieval directions."""
    out: dict = {}
    for direction in ("image_to_text", "text_to_image"):
        ranks = ranks_of_true(sim, direction)
        entry = {f"recall@{k}": float(np.mean(ranks <= k)) for k in ks}
        entry["median_rank"] = float(np.median(ranks))
        entry["mean_rank"] = float(np.mean(ranks))
        out[direction] = entry
    return out


def alignment(u: np.ndarray, v: np.ndarray) -> float:
    """Mean squared distance between paired embeddings."""
    return float(np.mean(np.sum((u - v) ** 2, axis=1)))


def _uniformity_one(a: np.ndarray) -> float:
    # ||a_i - a_j||^2 = 2 - 2 cos for unit vectors; use the Gram matrix.
    gram = a @ a.T
    sq_dist = np.maximum(2.0 - 2.0 * gram, 0.0)
    n = a.shape[0]
    iu = np.triu_indices(n, k=1)
    return float(np.log(np.mean(np.exp(-2.0 * sq_dist[iu]))))


def uniformity(u: np.ndarray, v: np.ndarray) -> float:
    """Wang & Isola uniformity, averaged over the two modalities."""
    return 0.5 * (_uniformity_one(u) + _uniformity_one(v))


def evaluate(model, x_img: np.ndarray, x_txt: np.ndarray) -> dict:
    """Full evaluation bundle: retrieval both ways + geometry."""
    u, v = model.encode(x_img, x_txt)
    sim = u @ v.T
    result = retrieval_metrics(sim)
    result["alignment"] = alignment(u, v)
    result["uniformity"] = uniformity(u, v)
    result["mean_positive_cosine"] = float(np.mean(np.diag(sim)))
    result["mean_negative_cosine"] = float(
        (sim.sum() - np.trace(sim)) / (sim.size - sim.shape[0])
    )
    return result
