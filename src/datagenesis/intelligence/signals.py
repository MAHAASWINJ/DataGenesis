"""The per-sample signals behind ADEA. All lie in [0, 1]. See docs/ALGORITHM_DESIGN.md for the formulas."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import AdeaConfig
from .neighbors import cluster, knn, normalise

EPS = 1e-12


@dataclass
class Signals:
    pred: np.ndarray
    p_label: np.ndarray
    uncertainty: np.ndarray
    difficulty: np.ndarray
    noise: np.ndarray
    noise_model: np.ndarray
    noise_knn: np.ndarray
    cluster: np.ndarray
    nn_similarity: np.ndarray
    emb: np.ndarray          # L2-normalised


def uncertainty(p: np.ndarray) -> np.ndarray:
    """Mean of normalised entropy and normalised least confidence."""
    c = p.shape[1]
    h = -(p * np.log(p.clip(EPS))).sum(1) / np.log(c)
    return (0.5 * h + 0.5 * (1 - p.max(1)) * c / (c - 1)).clip(0, 1)


def difficulty(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(1 - margin) / 2, with margin = p(label) - best other class."""
    rows = np.arange(len(y))
    own = p[rows, y]
    other = p.copy()
    other[rows, y] = -1
    return ((1 - (own - other.max(1))) / 2).clip(0, 1)


def noise_from_model(p: np.ndarray, y: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Confident-learning style disagreement.

    Probabilities are divided by each class's average self-confidence, so that a class the model is generally
    unsure about is not flagged wholesale. ``reference`` marks the out-of-sample rows used for that average.
    """
    n, c = p.shape
    rows = np.arange(n)
    own = p[rows, y]
    t = np.full(c, own[reference].mean() if reference.any() else own.mean())
    for j in range(c):
        m = reference & (y == j)
        if m.sum() >= 3:
            t[j] = own[m].mean()
    q = p / t.clip(0.05)
    mine = q[rows, y]
    q[rows, y] = 0
    top = q.max(1)
    return top / (top + mine + EPS)


def noise_from_neighbours(sim: np.ndarray, idx: np.ndarray, y: np.ndarray, classes: int) -> np.ndarray:
    """Neighbour-label disagreement, with votes tempered by class size so that rare classes can win."""
    votes = np.maximum(sim, 0) / np.sqrt(np.bincount(y, minlength=classes).clip(1))[y[idx]]
    tally = np.zeros((len(y), classes))
    np.add.at(tally, (np.arange(len(y))[:, None], y[idx]), votes)
    return 1 - tally[np.arange(len(y)), y] / tally.sum(1).clip(EPS)


def compute(p: np.ndarray, emb: np.ndarray, y: np.ndarray, member: np.ndarray, cfg: AdeaConfig, seed: int) -> Signals:
    """Signals for a whole training pool. ``member`` marks rows the scoring model was trained on.

    The model has already fitted the labels of members, so its confidence says little about them. Their noise
    estimate therefore uses neighbours only.
    """
    e = normalise(emb)
    n, classes = p.shape
    sim, idx = knn(e, cfg.knn)
    by_model = noise_from_model(p, y, ~member)
    by_knn = noise_from_neighbours(sim, idx, y, classes)
    k = cfg.clusters or min(256, max(2, int(np.sqrt(n / 2))))
    return Signals(
        pred=p.argmax(1), p_label=p[np.arange(n), y], uncertainty=uncertainty(p), difficulty=difficulty(p, y),
        noise=np.where(member, by_knn, (by_model + by_knn) / 2), noise_model=by_model, noise_knn=by_knn,
        cluster=cluster(e, min(k, n), seed), nn_similarity=sim[:, 0], emb=e)


def gradient_alignment(p: np.ndarray, emb: np.ndarray, y: np.ndarray, probe_p: np.ndarray, probe_emb: np.ndarray,
                       probe_y: np.ndarray, trust: np.ndarray | None = None) -> np.ndarray:
    """First-order benefit of training on each sample, measured on the probe split.

    The last-layer gradient of cross-entropy is (p - onehot(y)) h^T. Its inner product with the class-balanced
    probe gradient says how much one step on the sample lowers the probe loss. Computed without materialising
    any per-sample gradient.
    """
    c = p.shape[1]
    r = probe_p - np.eye(c)[probe_y]
    w = 1 / np.bincount(probe_y, minlength=c).clip(1)[probe_y]
    if trust is not None:
        w = w * trust
    g = (r * w[:, None]).T @ probe_emb
    return (((p - np.eye(c)[y]) @ g) * emb).sum(1)
