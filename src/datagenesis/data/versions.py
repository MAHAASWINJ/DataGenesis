"""Immutable dataset versions with lineage, checksums and a leakage guard.

A version is a Parquet manifest plus ``version.json``. The *root* version of a dataset holds every split.
An evolved version stores only its training rows and points to the root, whose evaluation rows are fixed.
Version identifiers hash the content and the parent, so equal inputs give equal versions.
"""

from __future__ import annotations

import os
import shutil
import stat
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from ..errors import IntegrityError, LeakageError, NotFoundError, ValidationError
from ..util import digest, file_sha256, read_json, replace, write_json
from .assets import AssetStore

SCHEMA: dict[str, Any] = {
    "sample_id": pl.String,
    "asset": pl.String,
    "row": pl.Int64,
    "label": pl.Int32,
    "split": pl.String,
    "sha": pl.String,
    "origin": pl.String,      # original | duplicate | synthetic
    "parent_id": pl.String,
    "op": pl.String,
}
SPLITS = ("train", "probe", "val", "test")
EVAL_SPLITS = ("val", "test")


@dataclass
class Version:
    id: str
    dataset: str
    parent: str | None
    root: str
    kind: str
    classes: list[str]
    shape: list[int]
    counts: dict[str, int]
    checksum: str
    created: str
    info: dict[str, Any] = field(default_factory=dict)


def _content_hash(frame: pl.DataFrame) -> str:
    cols = ["sample_id", "label", "split", "sha", "origin", "parent_id", "op"]
    return digest(frame.select(cols).sort("sample_id").rows(), 32)


class VersionStore:
    def __init__(self, home: Path) -> None:
        self.dir = home / "versions"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.assets = AssetStore(home / "assets")

    # -- writing ---------------------------------------------------------------------------------------
    def create_root(self, dataset: str, classes: list[str], frame: pl.DataFrame, info: dict | None = None) -> Version:
        frame = frame.select(SCHEMA.keys()).cast(SCHEMA)  # type: ignore[arg-type]
        bad = set(frame["split"].unique()) - set(SPLITS)
        if bad:
            raise ValidationError(f"unknown splits {bad}")
        train = frame.filter(~pl.col("split").is_in(EVAL_SPLITS))
        held = frame.filter(pl.col("split").is_in(EVAL_SPLITS))
        guard_leakage(train, held, train)
        return self._save(dataset, None, "root", classes, frame, info or {})

    def create_child(self, parent: Version, train: pl.DataFrame, kind: str, info: dict | None = None) -> Version:
        """Create a training version. Every row must trace back to the root's own training split."""
        train = train.select(SCHEMA.keys()).cast(SCHEMA)  # type: ignore[arg-type]
        root = self.manifest(parent.root)
        held = root.filter(pl.col("split") != "train")
        guard_leakage(train, held, root.filter(pl.col("split") == "train"))
        if set(train["split"].unique()) != {"train"}:
            raise LeakageError("a child version may contain only training rows")
        return self._save(parent.dataset, parent, kind, parent.classes, train, info or {})

    def _save(self, dataset: str, parent: Version | None, kind: str, classes: list[str],
              frame: pl.DataFrame, info: dict) -> Version:
        if frame.is_empty():
            raise ValidationError("a dataset version cannot be empty")
        if frame["sample_id"].n_unique() != frame.height:
            raise ValidationError("sample identifiers must be unique")
        lo, hi = frame["label"].min(), frame["label"].max()
        if lo < 0 or hi >= len(classes):  # type: ignore[operator]
            raise ValidationError("a label is outside the class list")
        vid = digest([dataset, classes, parent.id if parent else None, _content_hash(frame)], 16)
        final = self.dir / vid
        if final.exists():
            return self.get(vid)
        tmp = self.dir / f".tmp-{uuid.uuid4().hex}"
        tmp.mkdir()
        try:
            frame.sort("sample_id").write_parquet(tmp / "manifest.parquet", compression="zstd")
            version = Version(
                id=vid, dataset=dataset, parent=parent.id if parent else None, root=parent.root if parent else vid,
                kind=kind, classes=classes, shape=self.assets.meta(frame["asset"][0])["shape"],
                counts={s: n for s, n in frame.group_by("split").len().sort("split").iter_rows()},
                checksum=file_sha256(tmp / "manifest.parquet"), created=datetime.now(UTC).isoformat(), info=info,
            )
            write_json(tmp / "version.json", version.__dict__)
            replace(tmp, final)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        for f in final.iterdir():
            os.chmod(f, stat.S_IREAD)
        return version

    # -- reading ---------------------------------------------------------------------------------------
    def get(self, vid: str) -> Version:
        path = self.dir / vid / "version.json"
        if not vid.isalnum() or not path.is_file():
            raise NotFoundError(f"dataset version {vid} not found")
        return Version(**read_json(path))

    def manifest(self, vid: str, verify: bool = False) -> pl.DataFrame:
        version = self.get(vid)
        path = self.dir / vid / "manifest.parquet"
        if verify and file_sha256(path) != version.checksum:
            raise IntegrityError(f"manifest of version {vid} does not match its checksum")
        return pl.read_parquet(path)

    def split(self, vid: str, split: str) -> pl.DataFrame:
        """Rows of one split. Evaluation and probe rows always come from the root version."""
        version = self.get(vid)
        source = vid if split == "train" else version.root
        frame = pl.scan_parquet(self.dir / source / "manifest.parquet")
        return frame.filter(pl.col("split") == split).sort("sample_id").collect()

    def verify(self, vid: str) -> None:
        for asset in self.manifest(vid, verify=True)["asset"].unique():
            self.assets.verify(asset)

    def lineage(self, vid: str) -> list[Version]:
        out = [self.get(vid)]
        while out[-1].parent:
            out.append(self.get(out[-1].parent))
        return out

    def compare(self, a: str, b: str) -> dict[str, Any]:
        va, vb = self.get(a), self.get(b)
        if va.root != vb.root:
            raise ValidationError("versions belong to different datasets")
        fa, fb = self.split(a, "train"), self.split(b, "train")

        def dist(f: pl.DataFrame) -> list[int]:
            got = dict(f.group_by("label").len().iter_rows())
            return [got.get(i, 0) for i in range(len(va.classes))]

        added = fb.join(fa, on="sample_id", how="anti")
        removed = fa.join(fb, on="sample_id", how="anti")
        return {
            "a": a, "b": b, "size_a": fa.height, "size_b": fb.height, "added": added.height,
            "removed": removed.height, "kept": fa.height - removed.height,
            "synthetic_added": added.filter(pl.col("origin") == "synthetic").height,
            "classes": va.classes, "distribution_a": dist(fa), "distribution_b": dist(fb),
        }

    def images(self, frame: pl.DataFrame):
        return self.assets.read(frame["asset"].to_numpy(), frame["row"].to_numpy())


def guard_leakage(train: pl.DataFrame, held: pl.DataFrame, allowed: pl.DataFrame) -> None:
    """Reject training rows that are, copy, or derive from evaluation data."""
    held_ids, held_sha = set(held["sample_id"]), set(held["sha"])
    if held_ids & set(train["sample_id"]):
        raise LeakageError("evaluation samples found in training data")
    if held_sha & set(train["sha"]):
        raise LeakageError("training data contains exact copies of held-out images")
    synthetic = train.filter(pl.col("origin") == "synthetic")
    real = train.filter(pl.col("origin") != "synthetic")
    known = set(allowed["sample_id"])
    if not set(real["sample_id"]) <= known:
        raise LeakageError("training data contains samples from outside the training pool")
    parents = {p for ids in synthetic["parent_id"] for p in (ids or "").split("+")}
    if not parents <= known:
        raise LeakageError("a synthetic sample derives from data outside the training pool")
