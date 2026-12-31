"""Import: stream a source to storage, validate it, split it without leakage, and create the root version."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import polars as pl

from ..errors import ValidationError
from ..logs import get
from ..util import write_json
from .sources import Source
from .versions import SCHEMA, Version, VersionStore

log = get(__name__)


def assign_splits(frame: pl.DataFrame, seed: int, val: float, test: float, probe: float) -> pl.DataFrame:
    """Stratified, deterministic split assignment that respects official splits.

    Identical images are first grouped, and a group is never divided between splits. The probe split is taken
    from training data; it is used only to adapt ADEA's weights, never for training or for evaluation.
    """
    has = set(frame["split"].unique())
    groups = frame.filter(pl.col("split").is_in(["", "train"])).group_by("sha").agg(pl.col("label").first(), pl.len()).sort("sha")
    rng = np.random.default_rng(seed)
    labels, shas = groups["label"].to_numpy(), groups["sha"].to_numpy()
    fractions = [("test", 0.0 if "test" in has else test), ("val", 0.0 if "val" in has else val), ("probe", probe)]
    if sum(f for _, f in fractions) >= 1:
        raise ValidationError("split fractions must leave room for training data")
    assigned = np.full(len(groups), "train", dtype=object)
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        start = 0
        for name, frac in fractions:
            n = round(len(idx) * frac)
            if frac > 0 and len(idx) >= 4:
                n = max(1, n)
            assigned[idx[start:start + n]] = name
            start += n
    lookup = pl.DataFrame({"sha": shas, "new": assigned.astype(str)}, schema={"sha": pl.String, "new": pl.String})
    return (frame.join(lookup, on="sha", how="left", maintain_order="left")
            .with_columns(pl.when(pl.col("split").is_in(["", "train"])).then(pl.col("new")).otherwise(pl.col("split")).alias("split"))
            .drop("new"))


def ingest(store: VersionStore, source: Source, *, seed: int = 0, val: float = 0.1, test: float = 0.15,
           probe: float = 0.05, limit: int = 0) -> Version:
    labels: list[int] = []
    splits: list[str] = []
    names: list[str] = []
    blank: list[dict] = []

    def stream() -> Iterator[np.ndarray]:
        for r in source.records:
            if limit and len(labels) >= limit:
                return
            if not 0 <= r.label < len(source.classes):
                source.issues.append({"name": r.name, "kind": "bad_label", "detail": str(r.label)})
                continue
            if r.image.max() == r.image.min():
                blank.append({"name": r.name, "kind": "blank", "detail": "every pixel is the same"})
                continue
            labels.append(r.label)
            splits.append(r.split)
            names.append(r.name)
            yield r.image

    asset, hashes = store.assets.write(stream())
    issues = source.issues + blank
    frame = pl.DataFrame({
        "sample_id": [f"{asset[:8]}-{i:08d}" for i in range(len(labels))], "asset": asset,
        "row": np.arange(len(labels)), "label": labels, "split": splits, "sha": hashes,
        "origin": "original", "parent_id": None, "op": None, "name": names,
    })
    conflicts = frame.group_by("sha").agg(pl.col("label").n_unique().alias("n")).filter(pl.col("n") > 1)
    for sha, name in frame.join(conflicts, on="sha").select("sha", "name").iter_rows():
        issues.append({"name": name, "kind": "label_conflict", "detail": f"identical images {sha} have different labels"})

    frame = assign_splits(frame, seed, val, test, probe)
    # Official splits can overlap (they do in CIFAR). Keep the most protected copy and drop the rest.
    order = {"test": 0, "val": 1, "probe": 2, "train": 3}
    rank = frame.with_columns(pl.col("split").replace_strict(order, return_dtype=pl.Int8).alias("rank"))
    best = rank.group_by("sha").agg(pl.col("rank").min().alias("best"))
    leaked = rank.join(best, on="sha").filter(pl.col("rank") > pl.col("best"))
    for name in leaked["name"]:
        issues.append({"name": name, "kind": "cross_split_duplicate", "detail": "removed from the less protected split"})
    frame = frame.join(leaked, on="sample_id", how="anti")
    for s in ("train", "val", "test"):
        if frame.filter(pl.col("split") == s).is_empty():
            raise ValidationError(f"the {s} split is empty; the dataset is too small")
    kinds: dict[str, int] = {}
    for i in issues:
        kinds[i["kind"]] = kinds.get(i["kind"], 0) + 1
    exact = frame.height - frame["sha"].n_unique()
    version = store.create_root(source.name, source.classes, frame.select(SCHEMA.keys()), {
        "split_seed": seed, "issues": kinds, "exact_duplicates": exact,
        "fractions": {"val": val, "test": test, "probe": probe}})
    side = store.dir.parent / "issues"
    side.mkdir(exist_ok=True)
    write_json(side / f"{version.id}.json", issues)
    log.info("ingested", version=version.id, counts=version.counts, issues=kinds)
    return version
