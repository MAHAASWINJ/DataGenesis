"""Controlled corruption of real training data, with ground truth kept apart from the algorithms.

The images are real. Only the class balance, some training labels and some repeated rows are altered, so that
detection precision and recall can be measured. Validation and test rows are subsampled but never altered.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ..config import CorruptionConfig
from ..errors import ValidationError
from ..util import digest
from .versions import Version, VersionStore


def truth_path(store: VersionStore, root: str):
    return store.dir.parent / "truth" / f"{root}.parquet"


def _subsample(frame: pl.DataFrame, size: int, rng: np.random.Generator) -> pl.DataFrame:
    """Class-stratified subsample of an evaluation split."""
    if not size or size >= frame.height:
        return frame
    y = frame["label"].to_numpy()
    classes = np.unique(y)
    keep = [rng.permutation(np.flatnonzero(y == c))[: size // len(classes)] for c in classes]
    return frame[np.sort(np.concatenate(keep))]


def corrupt(store: VersionStore, base: Version, cfg: CorruptionConfig) -> Version:
    rng = np.random.default_rng(cfg.seed)
    n_classes = len(base.classes)
    train = store.split(base.id, "train")
    y = train["label"].to_numpy()
    pool = cfg.pool_size or train.height
    unique = round(pool * (1 - cfg.duplicate_fraction))

    # Exponential long tail over a random class order, so that no fixed class is always the rare one.
    profile = cfg.imbalance_ratio ** (-np.arange(n_classes) / max(n_classes - 1, 1))
    exact = profile / profile.sum() * unique
    want = np.floor(exact).astype(int)
    want[np.argsort(want - exact)[: unique - want.sum()]] += 1       # largest remainders, so sizes add up
    want = want[rng.permutation(n_classes)]
    picks = []
    for c in range(n_classes):
        have = rng.permutation(np.flatnonzero(y == c))
        if want[c] < 2 or len(have) < want[c]:
            raise ValidationError(f"class {base.classes[c]} has {len(have)} samples, the profile needs {want[c]}")
        picks.append(have[: want[c]])
    clean = train[np.sort(np.concatenate(picks))]

    # Duplicates: repeated rows of the same pixels, as produced by careless scraping or merging.
    n_dup = pool - unique
    source = clean[np.sort(rng.integers(0, clean.height, n_dup))] if n_dup else clean[:0]
    dups = source.with_columns(
        pl.Series("sample_id", [f"d{i:06d}-{s}" for i, s in enumerate(source["sample_id"])], dtype=pl.String),
        pl.lit("duplicate").alias("origin"), pl.col("sample_id").alias("parent_id"))
    frame = pl.concat([clean, dups.select(clean.columns)])

    # Symmetric label noise: a flipped label is always wrong. Copies are flipped independently.
    true = frame["label"].to_numpy().copy()
    noisy = true.copy()
    flip = rng.permutation(frame.height)[: round(frame.height * cfg.label_noise)]
    noisy[flip] = (true[flip] + rng.integers(1, n_classes, len(flip))) % n_classes
    frame = frame.with_columns(pl.Series("label", noisy, dtype=pl.Int32))

    val = _subsample(store.split(base.id, "val"), cfg.val_size, rng)
    test = _subsample(store.split(base.id, "test"), cfg.test_size, rng)
    # The probe belongs to the training side, so it gets the same label noise.
    probe = store.split(base.id, "probe")
    if probe.height:
        probe = _subsample(probe, max(200, pool // 20), rng)
        py = probe["label"].to_numpy().copy()
        pf = rng.permutation(len(py))[: round(len(py) * cfg.label_noise)]
        py[pf] = (py[pf] + rng.integers(1, n_classes, len(pf))) % n_classes
        probe = probe.with_columns(pl.Series("label", py, dtype=pl.Int32))
    root = store.create_root(f"{base.dataset}+{digest(cfg.model_dump(), 6)}", base.classes,
                             pl.concat([frame, probe, val, test]),
                             {"derived_from": base.id, "corruption": cfg.model_dump()})
    path = truth_path(store, root.id)
    path.parent.mkdir(exist_ok=True)
    pl.DataFrame({"sample_id": frame["sample_id"], "true_label": true, "noisy": noisy != true,
                  "duplicate": frame["origin"] == "duplicate"}).write_parquet(path)
    return root
