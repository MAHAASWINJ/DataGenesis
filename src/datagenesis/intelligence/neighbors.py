"""Cosine nearest neighbours with FAISS: exact for small sets, HNSW (approximate) for large ones."""

from __future__ import annotations

from typing import Any

import faiss
import numpy as np

EXACT_LIMIT = 20_000


def normalise(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def build_index(base: np.ndarray, exact_limit: int = EXACT_LIMIT):
    index: Any
    if len(base) <= exact_limit:
        index = faiss.IndexFlatIP(base.shape[1])
    else:
        index = faiss.IndexHNSWFlat(base.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction, index.hnsw.efSearch = 100, 64
    index.add(base)
    return index


def knn(base: np.ndarray, k: int, query: np.ndarray | None = None, exact_limit: int = EXACT_LIMIT) -> tuple[np.ndarray, np.ndarray]:
    """(similarity, index) of the k nearest rows. Without ``query``, each row's own entry is left out."""
    index = build_index(base, exact_limit)
    if query is not None:
        return index.search(query, min(k, len(base)))
    n = len(base)
    k = min(k, n - 1)
    sim, idx = index.search(base, k + 1)
    keep = idx != np.arange(n)[:, None]
    keep[keep.all(1), -1] = False            # self not returned (exact copies tie with it): drop the last
    return sim[keep].reshape(n, k), idx[keep].reshape(n, k)


def duplicate_groups(emb: np.ndarray, threshold: float, k: int = 10) -> np.ndarray:
    """Group id per row: connected components of the graph joining rows with similarity >= threshold."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(emb)
    if n < 2:
        return np.zeros(n, int)
    sim, idx = knn(normalise(emb), k)
    r, c = np.nonzero(sim >= threshold)
    return connected_components(coo_matrix((np.ones(len(r)), (r, idx[r, c])), (n, n)), directed=False)[1]


def cluster(emb: np.ndarray, k: int, seed: int) -> np.ndarray:
    km = faiss.Kmeans(emb.shape[1], k, niter=15, seed=seed, spherical=True, min_points_per_centroid=1,
                      max_points_per_centroid=256)
    km.train(emb)
    return km.index.search(emb, 1)[1][:, 0]
