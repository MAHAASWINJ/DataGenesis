"""Dataset profiling. DuckDB aggregates the Parquet manifest directly, without loading it into Python."""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np

from ..util import read_json
from .versions import VersionStore


def profile(store: VersionStore, vid: str, pixel_sample: int = 2000) -> dict[str, Any]:
    v = store.get(vid)
    path = (store.dir / vid / "manifest.parquet").as_posix()
    with duckdb.connect() as con:
        per_class = con.execute("SELECT split, label, count(*) FROM read_parquet(?) GROUP BY 1, 2", [path]).fetchall()
        origin = dict(con.execute("SELECT origin, count(*) FROM read_parquet(?) GROUP BY 1", [path]).fetchall())
        dup = con.execute("""SELECT coalesce(sum(n - 1), 0), count(*) FROM
            (SELECT count(*) n FROM read_parquet(?) GROUP BY sha HAVING count(*) > 1)""", [path]).fetchone()
    dist: dict[str, list[int]] = {}
    for split, label, n in per_class:
        dist.setdefault(split, [0] * len(v.classes))[label] = n
    train = store.split(vid, "train")
    take = train.sample(min(pixel_sample, train.height), seed=0)
    px = store.images(take).astype(np.float32) / 255
    counts = np.array(dist["train"], float)
    p = counts[counts > 0] / counts.sum()
    issues_file = store.dir.parent / "issues" / f"{v.root}.json"
    return {
        "version": vid, "classes": v.classes, "shape": v.shape, "counts": v.counts, "distribution": dist,
        "origins": origin, "exact_duplicates": int(dup[0]) if dup else 0, "duplicate_groups": int(dup[1]) if dup else 0,
        "imbalance_ratio": float(counts.max() / max(counts.min(), 1)),
        "class_balance": float(-(p * np.log(p)).sum() / np.log(len(counts))),
        "pixel_mean": px.mean((0, 1, 2)).round(4).tolist(), "pixel_std": px.std((0, 1, 2)).round(4).tolist(),
        "issues": read_json(issues_file) if issues_file.is_file() else [],
    }
