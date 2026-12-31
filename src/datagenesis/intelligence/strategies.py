"""Baseline selection strategies. Each returns k pool positions chosen from rows not yet in the dataset."""

from __future__ import annotations

import numpy as np

from .neighbors import knn
from .signals import Signals


def random_choice(free: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    return rng.permutation(free)[:k]


def class_balanced(free: np.ndarray, y: np.ndarray, member: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Always top up the smallest class, choosing at random within it."""
    if not len(free):
        return free
    counts = np.bincount(y[member], minlength=int(y.max()) + 1).astype(float)
    queues = {int(c): list(rng.permutation(free[y[free] == c])) for c in np.unique(y[free])}
    out: list[int] = []
    while len(out) < k and queues:
        c = min(queues, key=lambda j: (counts[j], j))
        out.append(int(queues[c].pop()))
        counts[c] += 1
        if not queues[c]:
            del queues[c]
    return np.array(out, int)


def uncertainty_only(free: np.ndarray, s: Signals, k: int) -> np.ndarray:
    return free[np.argsort(-s.uncertainty[free], kind="stable")][:k]


def k_center(free: np.ndarray, s: Signals, member: np.ndarray, k: int) -> np.ndarray:
    """Greedy k-center (core-set) selection in embedding space."""
    near = knn(s.emb[member], 1, s.emb[free])[0][:, 0].astype(np.float32)
    e = s.emb[free]
    out = []
    for _ in range(min(k, len(free))):
        i = int(np.argmin(near))
        out.append(i)
        np.maximum(near, e @ e[i], out=near)
        near[i] = np.inf
    return free[np.array(out, int)]
