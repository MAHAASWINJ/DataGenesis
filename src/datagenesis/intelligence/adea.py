"""ADEA: utility scoring, greedy selection, pruning and weight adaptation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import AdeaConfig
from .neighbors import knn
from .signals import Signals

NAMES = ("uncertainty", "diversity", "rarity", "difficulty", "redundancy", "noise")
SIGN = np.array([1, 1, 1, 1, -1, -1], float)


@dataclass
class Selection:
    chosen: np.ndarray            # pool positions, in the order they were chosen
    pruned: np.ndarray            # current members to drop
    utility: np.ndarray           # score when chosen, or at the end of selection for the rest; NaN for members
    components: np.ndarray        # (pool, 6) signal values matching ``utility``
    reasons: np.ndarray


def prior(cfg: AdeaConfig) -> np.ndarray:
    w = np.array([getattr(cfg.weights, n) for n in NAMES])
    return w / w.sum()


def rarity(counts: np.ndarray) -> np.ndarray:
    """1 for a class that is absent, 0 for the largest class."""
    return 1 - counts / max(counts.max(), 1)


def redundancy_floor(nn_similarity: np.ndarray, q: float) -> float:
    """Similarity where redundancy starts, taken from the pool itself: embedding scales vary per model."""
    return float(min(np.quantile(nn_similarity, q), 1 - 1e-4))


def select(s: Signals, y: np.ndarray, member: np.ndarray, k: int, weights: np.ndarray, cfg: AdeaConfig,
           difficulty: np.ndarray | None = None, penalty: np.ndarray | None = None, prune: bool = True) -> Selection:
    """Greedy maximisation of the utility.

    Uncertainty, difficulty and noise are fixed per round. Rarity, diversity and redundancy depend on what is
    already in the dataset, so they are refreshed after every pick; otherwise a batch could fill up with
    copies of a single useful image.
    """
    n, classes = len(y), int(max(y.max() + 1, 1))
    diff = s.difficulty if difficulty is None else difficulty
    pen = np.zeros(n) if penalty is None else penalty
    flagged = s.noise >= cfg.noise_threshold
    pruned = np.empty(0, int)
    if prune and cfg.prune_fraction > 0 and weights[5] > 0:
        # A member goes only when its neighbours disagree and the model, despite training on it, does too.
        bad = np.flatnonzero(member & flagged & (s.pred != y))
        pruned = bad[np.argsort(-s.noise[bad], kind="stable")][: int(member.sum() * cfg.prune_fraction)]
    current = member.copy()
    current[pruned] = False
    open_ = ~member & ~(flagged if cfg.exclude_flagged and weights[5] > 0 else np.zeros(n, bool))
    total = min(k + len(pruned), int(open_.sum()))

    counts = np.bincount(y[current], minlength=classes).astype(float)
    nc = int(s.cluster.max()) + 1
    in_pool = np.bincount(s.cluster, minlength=nc) / n
    in_set = np.bincount(s.cluster[current], minlength=nc).astype(float)
    if current.any():
        nearest = np.zeros(n, np.float32)
        nearest[~member] = knn(s.emb[current], 1, s.emb[~member])[0][:, 0]
    else:
        nearest = np.full(n, -1, np.float32)
    floor = redundancy_floor(s.nn_similarity, cfg.redundancy_quantile)
    gap = 1 - nearest[open_]
    scale = max(float(np.quantile(gap, 0.95)) if gap.size else 1.0, 1e-6)

    comp = np.zeros((n, 6))
    comp[:, 0], comp[:, 3], comp[:, 5] = s.uncertainty, diff, s.noise
    signed = weights * SIGN

    def refresh() -> np.ndarray:
        deficit = (1 - (in_set / max(in_set.sum(), 1)) / np.maximum(in_pool, 1e-12)).clip(0, 1)
        comp[:, 1] = 0.5 * deficit[s.cluster] + 0.5 * ((1 - nearest) / scale).clip(0, 1)
        comp[:, 2] = rarity(counts)[y]
        comp[:, 4] = ((nearest - floor) / (1 - floor)).clip(0, 1)
        return comp @ signed - pen

    chosen: list[int] = []
    taken_u: list[float] = []
    taken_c: list[np.ndarray] = []
    for _ in range(total):
        u = refresh()
        i = int(np.argmax(np.where(open_, u, -np.inf)))
        chosen.append(i)
        taken_u.append(float(u[i]))
        taken_c.append(comp[i].copy())
        open_[i] = False
        counts[y[i]] += 1
        in_set[s.cluster[i]] += 1
        np.maximum(nearest, s.emb @ s.emb[i], out=nearest)
    utility = refresh()
    if chosen:
        utility[chosen], comp[chosen] = taken_u, np.array(taken_c)
    utility[member] = np.nan

    reasons = np.full(n, "lower utility", dtype=object)
    reasons[~member & (comp[:, 4] > 0.5)] = "redundant"
    reasons[~member & flagged] = "possible label noise"
    reasons[member] = "already in dataset"
    reasons[chosen] = "selected"
    reasons[pruned] = "removed: possible label noise"
    return Selection(np.array(chosen, int), pruned, utility, comp, reasons)


def adapt(weights: np.ndarray, previous: np.ndarray, benefit: np.ndarray, cfg: AdeaConfig) -> tuple[np.ndarray, np.ndarray]:
    """Multiplicative-weights update from the round just finished.

    ``previous`` holds last round's signals for samples that were *not* used, and ``benefit`` their measured
    first-order benefit under the retrained model. A signal that ranked beneficial samples highly gains weight.
    Penalties are judged by the opposite sign. Weights stay within bounds of the prior.
    """
    base = prior(cfg)
    reward = np.zeros(6)
    if len(benefit) >= 10:
        target = _ranks(benefit)
        for j in range(6):
            if np.ptp(previous[:, j]) > 1e-9 and np.ptp(target) > 0:
                reward[j] = SIGN[j] * np.corrcoef(_ranks(previous[:, j]), target)[0, 1]
    new = weights * np.exp(cfg.adapt_rate * reward)
    new = new / new.sum()
    lo, hi = cfg.adapt_bounds
    new = np.clip(new, base * lo, base * hi)
    return new / new.sum(), reward


def _ranks(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(x)
