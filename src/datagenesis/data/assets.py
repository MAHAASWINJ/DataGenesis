"""Pixel storage: write-once shards of uint8 arrays, read through memory maps.

An *asset* is a directory of ``shard-XXXXX.npy`` files of shape (n, H, W, C). Training reads random rows
without loading a shard into RAM. Dataset versions refer to pixels by (asset, row), so many versions share
the same bytes.
"""

from __future__ import annotations

import hashlib
import shutil
import uuid
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from ..errors import IntegrityError, NotFoundError, ValidationError
from ..util import digest, file_sha256, read_json, replace, write_json

SHARD_ROWS = 8192


def image_hash(img: np.ndarray) -> str:
    return hashlib.sha256(str(img.shape).encode() + np.ascontiguousarray(img).tobytes()).hexdigest()[:24]


class AssetStore:
    def __init__(self, root: Path, open_shards: int = 64) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._maps: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._limit = open_shards
        self._meta: dict[str, dict] = {}

    def write(self, images: Iterable[np.ndarray], shard_rows: int = SHARD_ROWS) -> tuple[str, list[str]]:
        """Stream images to disk one shard at a time. Returns (asset id, one content hash per image)."""
        tmp = self.root / f".tmp-{uuid.uuid4().hex}"
        tmp.mkdir()
        hashes: list[str] = []
        shards: list[dict] = []
        buffer: list[np.ndarray] = []
        shape: tuple[int, ...] | None = None

        def flush() -> None:
            path = tmp / f"shard-{len(shards):05d}.npy"
            np.save(path, np.stack(buffer))
            shards.append({"rows": len(buffer), "sha256": file_sha256(path)})
            buffer.clear()

        try:
            for img in images:
                if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] not in (1, 3):
                    raise ValidationError(f"expected uint8 HxWx1 or HxWx3 image, got {img.dtype} {img.shape}")
                if shape is None:
                    shape = img.shape
                elif img.shape != shape:
                    raise ValidationError(f"image shape {img.shape} differs from {shape}")
                hashes.append(image_hash(img))
                buffer.append(np.array(img))
                if len(buffer) == shard_rows:
                    flush()
            if buffer:
                flush()
            if shape is None:
                raise ValidationError("no images to store")
            asset = digest([shape, shard_rows, hashes], 20)
            final = self.root / asset
            if final.exists():
                shutil.rmtree(tmp)
                return asset, hashes
            write_json(tmp / "asset.json", {"id": asset, "shape": shape, "shard_rows": shard_rows,
                                            "rows": len(hashes), "shards": shards})
            replace(tmp, final)
            return asset, hashes
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise

    def meta(self, asset: str) -> dict:
        if asset not in self._meta:
            path = self.root / asset / "asset.json"
            if not path.is_file():
                raise NotFoundError(f"asset {asset} not found")
            self._meta[asset] = read_json(path)
        return self._meta[asset]

    def _map(self, asset: str, shard: int) -> np.ndarray:
        key = (asset, shard)
        if key in self._maps:
            self._maps.move_to_end(key)
        else:
            self._maps[key] = np.load(self.root / asset / f"shard-{shard:05d}.npy", mmap_mode="r")
            if len(self._maps) > self._limit:
                self._maps.popitem(last=False)
        return self._maps[key]

    def read(self, assets: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Gather images at (assets[i], rows[i]) into one new array."""
        if len(rows) == 0:
            raise ValidationError("cannot read an empty batch")
        first = self.meta(str(assets[0]))
        out = np.empty((len(rows), *first["shape"]), dtype=np.uint8)
        for asset in np.unique(assets):
            m = self.meta(str(asset))
            here = np.flatnonzero(assets == asset)
            shard = rows[here] // m["shard_rows"]
            for s in np.unique(shard):
                pick = here[shard == s]
                out[pick] = self._map(str(asset), int(s))[rows[pick] - int(s) * m["shard_rows"]]
        return out

    def verify(self, asset: str) -> None:
        for i, s in enumerate(self.meta(asset)["shards"]):
            path = self.root / asset / f"shard-{i:05d}.npy"
            if not path.is_file() or file_sha256(path) != s["sha256"]:
                raise IntegrityError(f"asset {asset} shard {i} is missing or corrupted")

    def close(self) -> None:
        self._maps.clear()


def batches(n: int, size: int) -> Iterator[slice]:
    for start in range(0, n, size):
        yield slice(start, min(n, start + size))
