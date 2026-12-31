"""Readers for supported datasets. Each yields images lazily; nothing downloads unless asked to."""

from __future__ import annotations

import gzip
import hashlib
import pickle
import shutil
import struct
import tarfile
import urllib.request
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from ..errors import ValidationError
from ..logs import get

log = get(__name__)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".ppm"}
Image.MAX_IMAGE_PIXELS = 50_000_000


@dataclass
class Record:
    image: np.ndarray
    label: int
    split: str        # train | test | val | "" when the dataset has no official split
    name: str


@dataclass
class Source:
    name: str
    classes: list[str]
    records: Iterator[Record]
    issues: list[dict] = field(default_factory=list)   # filled while records are consumed


@dataclass(frozen=True)
class Download:
    url: str
    file: str
    md5: str
    mb: int


FM = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
DOWNLOADS: dict[str, list[Download]] = {
    "fashion_mnist": [
        Download(FM + "train-images-idx3-ubyte.gz", "train-images-idx3-ubyte.gz", "8d4fb7e6c68d591d4c3dfef9ec88bf0d", 26),
        Download(FM + "train-labels-idx1-ubyte.gz", "train-labels-idx1-ubyte.gz", "25c81989df183df01b3e8a0aad5dffbe", 1),
        Download(FM + "t10k-images-idx3-ubyte.gz", "t10k-images-idx3-ubyte.gz", "bef4ecab320f06d8554ea6380940ec79", 5),
        Download(FM + "t10k-labels-idx1-ubyte.gz", "t10k-labels-idx1-ubyte.gz", "bb300cfdad3c16e7a12a480ee83cd310", 1),
    ],
    "cifar10": [Download("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", "cifar-10-python.tar.gz",
                         "c58f30108f718f92721af3b95e74349a", 163)],
    "cifar100": [Download("https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz", "cifar-100-python.tar.gz",
                          "eb9058c3a382ffc7106e4002c42a8d85", 161)],
    "tiny_imagenet": [Download("http://cs231n.stanford.edu/tiny-imagenet-200.zip", "tiny-imagenet-200.zip",
                               "90528d7ca1a48142e341f4ef8d21d0de", 237)],
}
FASHION = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def _md5(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, raw: Path) -> None:
    """Explicit download step. Verifies the publisher's checksum before a file is accepted."""
    if name not in DOWNLOADS:
        raise ValidationError(f"no download for {name!r}; choose from {sorted(DOWNLOADS)}")
    folder = raw / name
    folder.mkdir(parents=True, exist_ok=True)
    for d in DOWNLOADS[name]:
        target = folder / d.file
        if target.is_file() and _md5(target) == d.md5:
            continue
        log.info("downloading", file=d.file, size_mb=d.mb)
        part = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(d.url, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if _md5(part) != d.md5:
            part.unlink()
            raise ValidationError(f"{d.file}: checksum mismatch, download rejected")
        part.replace(target)


def _need(path: Path, name: str) -> Path:
    if not path.is_file():
        raise ValidationError(f"{path.name} not found; run: dg download {name}")
    return path


def _idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        dims = struct.unpack(">HBB", f.read(4))[2]
        shape = struct.unpack(">" + "I" * dims, f.read(4 * dims))
        return np.frombuffer(f.read(), np.uint8).reshape(shape)


def fashion_mnist(raw: Path) -> Source:
    folder = raw / "fashion_mnist"

    def rows() -> Iterator[Record]:
        for prefix, split in (("train", "train"), ("t10k", "test")):
            x = _idx(_need(folder / f"{prefix}-images-idx3-ubyte.gz", "fashion_mnist"))
            y = _idx(_need(folder / f"{prefix}-labels-idx1-ubyte.gz", "fashion_mnist"))
            for i in range(len(y)):
                yield Record(x[i][..., None], int(y[i]), split, f"{prefix}/{i}")

    return Source("fashion_mnist", FASHION, rows())


def cifar(raw: Path, name: str) -> Source:
    archive = _need(raw / name / DOWNLOADS[name][0].file, name)
    fine = name == "cifar100"

    def member(tar: tarfile.TarFile, path: str) -> dict:
        f = tar.extractfile(path)
        assert f is not None
        # The archive's checksum was verified against the publisher's value when it was downloaded.
        return pickle.load(f, encoding="latin1")  # noqa: S301

    if _md5(archive) != DOWNLOADS[name][0].md5:
        raise ValidationError(f"{archive.name}: checksum mismatch")
    with tarfile.open(archive) as tar:
        classes = (member(tar, "cifar-100-python/meta")["fine_label_names"] if fine
                   else member(tar, "cifar-10-batches-py/batches.meta")["label_names"])

    def rows() -> Iterator[Record]:
        parts = ([("cifar-100-python/train", "train"), ("cifar-100-python/test", "test")] if fine
                 else [(f"cifar-10-batches-py/data_batch_{i}", "train") for i in range(1, 6)]
                 + [("cifar-10-batches-py/test_batch", "test")])
        with tarfile.open(archive) as tar:
            for path, split in parts:
                d = member(tar, path)
                x = d["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
                for i, y in enumerate(d["fine_labels" if fine else "labels"]):
                    yield Record(x[i], int(y), split, f"{path.rsplit('/', 1)[-1]}/{i}")

    return Source(name, list(classes), rows())


def digits() -> Source:
    """Real handwritten digits bundled with scikit-learn (UCI, 1,797 images of 8x8). No download."""
    from sklearn.datasets import load_digits

    data = load_digits()

    def rows() -> Iterator[Record]:
        for i, (img, y) in enumerate(zip(data.images, data.target, strict=True)):
            big = np.kron((img * 15.9375).astype(np.uint8), np.ones((2, 2), np.uint8))
            yield Record(big[..., None], int(y), "", f"digits/{i}")

    return Source("digits", [str(i) for i in range(10)], rows())


def folder(path: Path, name: str, image_size: int = 32, grayscale: bool = False) -> Source:
    """Folder datasets: ``class/image`` or ``train|val|test/class/image``. Bad files are recorded, not fatal."""
    if not path.is_dir():
        raise ValidationError(f"{path} is not a folder")
    aliases = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}
    subs = sorted(p for p in path.iterdir() if p.is_dir())
    if len(subs) == 1 and subs[0].name.lower() not in aliases and any(q.is_dir() for q in subs[0].iterdir()):
        path, subs = subs[0], sorted(p for p in subs[0].iterdir() if p.is_dir())
    split_dirs = [(aliases[p.name.lower()], p) for p in subs if p.name.lower() in aliases]
    if len(split_dirs) != len(subs):
        split_dirs = [("", path)]
    classes = sorted({c.name for _, s in split_dirs for c in s.iterdir() if c.is_dir()})
    if len(classes) < 2:
        raise ValidationError("need at least two class folders that contain images")
    src = Source(name, classes, iter(()))

    def rows() -> Iterator[Record]:
        for split, base in split_dirs:
            for label, cls in enumerate(classes):
                for f in sorted((base / cls).rglob("*")) if (base / cls).is_dir() else []:
                    if not f.is_file():
                        continue
                    rel = f.relative_to(path).as_posix()
                    if f.suffix.lower() not in IMAGE_EXTENSIONS:
                        src.issues.append({"name": rel, "kind": "unsupported", "detail": f.suffix or "no extension"})
                        continue
                    try:
                        with Image.open(f) as im:
                            small = im.convert("L" if grayscale else "RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
                            arr = np.asarray(small, np.uint8)
                    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
                        src.issues.append({"name": rel, "kind": "corrupted", "detail": str(e)[:200]})
                        continue
                    yield Record(arr[..., None] if grayscale else arr, label, split, rel)

    src.records = rows()
    return src


def extract_zip(archive: Path, target: Path, max_bytes: int = 4 << 30, max_files: int = 500_000) -> None:
    """Unpack an uploaded archive; refuses path traversal, links and oversized contents."""
    base = target.resolve()
    with zipfile.ZipFile(archive) as z:
        infos = z.infolist()
        if len(infos) > max_files or sum(i.file_size for i in infos) > max_bytes:
            raise ValidationError("archive is too large when unpacked")
        for i in infos:
            if not (base / i.filename).resolve().is_relative_to(base) or (i.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValidationError(f"unsafe path in archive: {i.filename}")
        z.extractall(base)


def tiny_imagenet(raw: Path) -> Source:
    archive = _need(raw / "tiny_imagenet" / "tiny-imagenet-200.zip", "tiny_imagenet")
    z = zipfile.ZipFile(archive)
    base = "tiny-imagenet-200/"
    wnids = sorted(z.read(base + "wnids.txt").decode().split())
    words = dict(line.split("\t", 1) for line in z.read(base + "words.txt").decode().splitlines() if "\t" in line)
    index = {w: i for i, w in enumerate(wnids)}

    def load(name: str) -> np.ndarray:
        with z.open(name) as f, Image.open(f) as im:
            return np.asarray(im.convert("RGB"), np.uint8)

    def rows() -> Iterator[Record]:
        for n in sorted(z.namelist()):
            if n.startswith(base + "train/") and n.endswith(".JPEG"):
                yield Record(load(n), index[n.split("/")[2]], "train", n[len(base):])
        # The official test labels are not public, so the official validation set serves as the test set.
        for line in z.read(base + "val/val_annotations.txt").decode().splitlines():
            file, wnid = line.split("\t")[:2]
            yield Record(load(f"{base}val/images/{file}"), index[wnid], "test", f"val/{file}")

    return Source("tiny_imagenet", [words.get(w, w).split(",")[0] for w in wnids], rows())


def huggingface(repo: str, image_key: str = "image", label_key: str = "label", image_size: int = 32) -> Source:
    """Any Hugging Face image-classification dataset, streamed so it never has to fit in RAM."""
    import datasets

    data = datasets.load_dataset(repo, streaming=True)
    first = next(iter(data.values()))
    names = getattr((first.features or {}).get(label_key), "names", None)
    if not names:
        raise ValidationError(f"{repo}: column {label_key!r} has no class names")
    src = Source(repo.replace("/", "_"), list(names), iter(()))
    alias = {"train": "train", "validation": "val", "valid": "val", "val": "val", "test": "test"}

    def rows() -> Iterator[Record]:
        for part, stream in data.items():
            if part not in alias:
                continue
            for i, item in enumerate(stream):
                im = item[image_key].convert("RGB").resize((image_size, image_size))
                yield Record(np.asarray(im, np.uint8), int(item[label_key]), alias[part], f"{part}/{i}")

    src.records = rows()
    return src


def open_source(kind: str, raw: Path, *, path: Path | None = None, name: str = "", image_size: int = 32,
                grayscale: bool = False) -> Source:
    if kind == "digits":
        return digits()
    if kind == "fashion_mnist":
        return fashion_mnist(raw)
    if kind in ("cifar10", "cifar100"):
        return cifar(raw, kind)
    if kind == "tiny_imagenet":
        return tiny_imagenet(raw)
    if kind == "folder":
        if path is None:
            raise ValidationError("folder import needs a path")
        return folder(path, name or path.name, image_size, grayscale)
    if kind == "huggingface":
        return huggingface(name, image_size=image_size)
    raise ValidationError(f"unknown source {kind!r}")
