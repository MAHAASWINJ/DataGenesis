"""Export and re-import of versions as WebDataset tar shards or Parquet image shards."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from ..errors import ValidationError
from .assets import batches
from .versions import VersionStore


def _png(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img[..., 0] if img.shape[2] == 1 else img).save(buf, "PNG")
    return buf.getvalue()


def export(store: VersionStore, vid: str, out: Path, fmt: str = "webdataset", shard_rows: int = 5000) -> list[Path]:
    """Write every split. Reads one shard's worth of images at a time."""
    if fmt not in ("webdataset", "parquet"):
        raise ValidationError("format must be webdataset or parquet")
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for split in ("train", "val", "test"):
        frame = store.split(vid, split)
        for n, part in enumerate(batches(frame.height, shard_rows)):
            rows: pl.DataFrame = frame[part]
            images = store.images(rows)
            if fmt == "parquet":
                path = out / f"{split}-{n:05d}.parquet"
                table = pa.table({"image": [_png(i) for i in images], "label": rows["label"].to_arrow(),
                                  "sample_id": rows["sample_id"].to_arrow()})
                pq.write_table(table, path, compression="zstd")
            else:
                import webdataset as wds

                path = out / f"{split}-{n:05d}.tar"
                # An open file, not a path: WebDataset reads "E:" in a Windows path as a URL scheme.
                with open(path, "wb") as raw, wds.TarWriter(raw) as tar:
                    for sid, label, img in zip(rows["sample_id"], rows["label"], images, strict=True):
                        tar.write({"__key__": sid, "png": _png(img), "cls": str(label).encode()})
            files.append(path)
    return files
