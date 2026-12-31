"""Controlled synthetic samples for underrepresented classes.

Each sample comes from trusted training rows, by an Albumentations transform or by interpolating two images of
the same class. The current model must still recognise the label, otherwise the sample is discarded.
"""

from __future__ import annotations

from dataclasses import dataclass

import albumentations as A
import numpy as np
import polars as pl
from torch import nn

from ..config import AugmentConfig
from ..data.assets import image_hash
from ..data.versions import SCHEMA, VersionStore
from ..util import digest


@dataclass
class Synthetic:
    frame: pl.DataFrame
    attempted: int
    rejected: int


def _transform(seed: int, channels: int) -> A.Compose:
    ops: list = [A.Affine(rotate=(-12, 12), translate_percent=(-0.08, 0.08), scale=(0.9, 1.1), p=1.0),
                 A.RandomBrightnessContrast(0.15, 0.15, p=0.5)]
    if channels == 3:
        ops.append(A.HueSaturationValue(8, 15, 10, p=0.3))
    return A.Compose(ops, seed=seed)


def quotas(counts: np.ndarray, budget: int) -> np.ndarray:
    """Give the budget one by one to the smallest class, and only while it is below the class average."""
    counts, out = counts.astype(float).copy(), np.zeros(len(counts), int)
    target = counts.mean()
    for _ in range(budget):
        c = int(np.argmin(counts))
        if counts[c] >= target:
            break
        counts[c] += 1
        out[c] += 1
    return out


def generate(store: VersionStore, train: pl.DataFrame, noise: np.ndarray, model: nn.Module, mean: list[float],
             std: list[float], classes: int, budget: int, cfg: AugmentConfig, seed: int) -> Synthetic:
    """``noise`` is aligned with ``train``. Synthetic rows are never used as parents."""
    from ..ml.engine import predict_images

    empty = Synthetic(pl.DataFrame(schema=SCHEMA), 0, 0)
    y = train["label"].to_numpy()
    need = quotas(np.bincount(y, minlength=classes), budget)
    if not need.any():
        return empty
    rng = np.random.default_rng([seed, 11])
    usable = (train["origin"] != "synthetic").to_numpy() & (noise < cfg.max_parent_noise)
    images: list[np.ndarray] = []
    meta: list[tuple[int, str, str]] = []
    tf = _transform(seed, store.assets.meta(train["asset"][0])["shape"][2])
    for c in np.flatnonzero(need):
        parents = np.flatnonzero(usable & (y == c))
        if not len(parents):
            continue
        # Make some spare candidates because the consistency check rejects a share of them.
        order = np.concatenate([rng.permutation(parents) for _ in range(cfg.per_parent)])[: need[c] * 2]
        base = store.images(train[order])
        for i, img in zip(order, base, strict=True):
            if len(parents) > 1 and rng.random() < cfg.mix_probability:
                j = int(rng.choice(parents[parents != i]))
                a = rng.uniform(0.5, 0.8)
                out = np.rint(a * img + (1 - a) * store.images(train[[j]])[0]).astype(np.uint8)
                meta.append((int(c), f"{train['sample_id'][int(i)]}+{train['sample_id'][j]}", f"mix:{a:.3f}"))
            else:
                out = tf(image=img)["image"].reshape(img.shape)
                meta.append((int(c), train["sample_id"][int(i)], "albumentations"))
            images.append(out)
    if not images:
        return empty
    # An unlucky transform can reproduce its parent exactly; such copies add nothing.
    known = set(train["sha"])
    fresh = [i for i, h in enumerate(map(image_hash, images)) if h not in known and not known.add(h)]  # type: ignore[func-returns-value]
    if not fresh:
        return empty
    images, meta = [images[i] for i in fresh], [meta[i] for i in fresh]
    stack = np.stack(images)
    p = predict_images(model, stack, mean, std)
    labels = np.array([m[0] for m in meta])
    conf = p[np.arange(len(labels)), labels]
    ok = conf >= cfg.min_confidence
    keep = np.concatenate([np.flatnonzero(ok & (labels == c))[: need[c]] for c in np.flatnonzero(need)])
    rejected = int((~ok).sum())
    if not len(keep):
        return Synthetic(empty.frame, len(meta), rejected)
    asset, hashes = store.assets.write(stack[i] for i in keep)
    tag = digest([asset, seed], 8)
    rows = [{"sample_id": f"s{tag}-{n:05d}", "asset": asset, "row": n, "label": meta[i][0], "split": "train",
             "sha": hashes[n], "origin": "synthetic", "parent_id": meta[i][1], "op": meta[i][2]} for n, i in enumerate(keep)]
    return Synthetic(pl.DataFrame(rows, schema=SCHEMA), len(meta), rejected)
