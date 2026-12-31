"""Training and inference.

Every batch and augmentation is a pure function of (seed, step), so a run resumed from a checkpoint sees
exactly the data an uninterrupted run would have seen. Finished runs are cached by a fingerprint of the
training rows and the configuration.
"""

from __future__ import annotations

import math
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from ..config import TrainConfig, settings
from ..data.assets import batches
from ..data.versions import Version, VersionStore
from ..errors import ValidationError
from ..logs import get
from ..util import ResourceMonitor, digest, read_json, replace, write_json
from .metrics import classification
from .models import build

log = get(__name__)
ENGINE_VERSION = 3       # bump when a change here would alter results, so that old caches are not reused
Progress = Callable[[dict[str, Any]], None]


@dataclass
class Trained:
    dir: Path
    result: dict[str, Any]
    cached: bool


def device_of(cfg: TrainConfig) -> torch.device:
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise ValidationError("CUDA was requested but is not available")
    return torch.device("cuda" if cfg.device != "cpu" and torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002  (third-party code may use the global generator)
    torch.manual_seed(seed)
    if settings().threads:
        torch.set_num_threads(settings().threads)


class Batcher:
    """Deterministic shuffled batches: epoch e uses the permutation seeded by (seed, e)."""

    def __init__(self, n: int, size: int, seed: int) -> None:
        self.n, self.size, self.seed = n, min(size, n), seed
        self.per_epoch = max(1, n // self.size)
        self._epoch, self._perm = -1, np.empty(0, int)

    def __call__(self, step: int) -> np.ndarray:
        epoch, i = divmod(step, self.per_epoch)
        if epoch != self._epoch:
            self._perm = np.random.default_rng([self.seed, epoch]).permutation(self.n)
            self._epoch = epoch
        return self._perm[i * self.size:(i + 1) * self.size]


def light_augment(x: np.ndarray, pad: int, flip: bool, rng: np.random.Generator) -> np.ndarray:
    """Random crop with padding and horizontal flip. The same light policy applies to every strategy."""
    n, h, w = x.shape[0], x.shape[1], x.shape[2]
    if pad:
        big = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
        rows = rng.integers(0, 2 * pad + 1, (n, 1)) + np.arange(h)
        cols = rng.integers(0, 2 * pad + 1, (n, 1)) + np.arange(w)
        x = big[np.arange(n)[:, None, None], rows[:, :, None], cols[:, None, :]]
    if flip:
        x = np.where(rng.random((n, 1, 1, 1)) < 0.5, x[:, :, ::-1], x)
    return x


def to_tensor(x: np.ndarray, mean: list[float], std: list[float], device: torch.device) -> torch.Tensor:
    # Copy into a fresh NCHW tensor. Never let channels_last reach the model: with PyTorch 2.16 / oneDNN on an AVX2
    # CPU it gave wrong, varying gradients for strided 1x1 convolutions, and sometimes crashed. A plain permute is not
    # enough, because the strides of a one-channel image also pass for channels_last.
    n, h, w, c = x.shape
    t = torch.empty((n, c, h, w), device=device)
    t.copy_(torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2)).div_(255)
    view = (1, -1, 1, 1)
    return (t - torch.tensor(mean, device=device).view(view)) / torch.tensor(std, device=device).view(view)


def fingerprint(train: pl.DataFrame, root: str, cfg: TrainConfig) -> str:
    rows = train.select("sample_id", "sha", "label").sort("sample_id").rows()
    return digest([ENGINE_VERSION, root, digest(rows, 32), cfg.model_dump()], 20)


def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(obj, tmp)
    replace(tmp, path)


def predict(model: nn.Module, store: VersionStore, frame: pl.DataFrame, mean: list[float], std: list[float],
            embeddings: bool = False, batch: int = 512) -> tuple[np.ndarray, np.ndarray | None]:
    """Softmax probabilities and, if asked, embeddings. Streams through memory-mapped shards."""
    device = next(model.parameters()).device
    assets, rows = frame["asset"].to_numpy(), frame["row"].to_numpy()
    probs, embs = [], []
    model.eval()
    with torch.inference_mode():
        for s in batches(frame.height, batch):
            logits, h = model(to_tensor(store.assets.read(assets[s], rows[s]), mean, std, device))
            probs.append(logits.softmax(1).cpu().numpy())
            if embeddings:
                embs.append(h.cpu().numpy())
    return np.concatenate(probs), np.concatenate(embs) if embeddings else None


def predict_images(model: nn.Module, x: np.ndarray, mean: list[float], std: list[float], batch: int = 512) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(to_tensor(x[s], mean, std, device))[0].softmax(1).cpu().numpy() for s in batches(len(x), batch)])


def evaluate(model: nn.Module, store: VersionStore, frame: pl.DataFrame, mean: list[float], std: list[float],
             classes: int) -> dict[str, Any]:
    probs, _ = predict(model, store, frame, mean, std)
    y = frame["label"].to_numpy()
    out = classification(y, probs.argmax(1), classes)
    out["loss"] = float(-np.log(probs[np.arange(len(y)), y].clip(1e-12)).mean())
    return out


def train(store: VersionStore, version: Version, cfg: TrainConfig, runs: Path,
          progress: Progress | None = None, stop_at: int | None = None) -> Trained:
    """Train on a version's training rows, keeping the checkpoint with the best validation macro-F1.

    ``stop_at`` interrupts after that many steps; tests use it to prove that resuming is exact.
    """
    frame, val = store.split(version.id, "train"), store.split(version.id, "val")
    key = fingerprint(frame, version.root, cfg)
    out = runs / key
    done = out / "result.json"
    if done.is_file():
        return Trained(out, read_json(done), True)
    out.mkdir(parents=True, exist_ok=True)
    classes = len(version.classes)
    device = device_of(cfg)
    seed_everything(cfg.seed)
    model = build(cfg, version.shape, classes).to(device)

    sample = frame.sample(min(2000, frame.height), seed=0)
    px = store.images(sample).astype(np.float32) / 255
    mean, std = px.mean((0, 1, 2)).tolist(), np.maximum(px.std((0, 1, 2)), 1e-3).tolist()

    opt: torch.optim.Optimizer
    if cfg.optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay, nesterov=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), cfg.lr, weight_decay=cfg.weight_decay)
    warm = max(1, int(cfg.steps * cfg.warmup_fraction))

    def lr_at(step: int) -> float:
        if step < warm:
            return cfg.lr * (step + 1) / warm
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, cfg.steps - warm)))

    start, history, best, bad, spent = 0, [], -1.0, 0, 0.0
    ckpt = out / "last.pt"
    if ckpt.is_file():
        s = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        start, history, best, bad, spent = s["step"], s["history"], s["best"], s["bad"], s["seconds"]
        log.info("resuming training", run=key, step=start)

    assets, rows, labels = frame["asset"].to_numpy(), frame["row"].to_numpy(), frame["label"].to_numpy().astype(np.int64)
    batcher = Batcher(frame.height, cfg.batch_size, cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    running, count, stopped, step = 0.0, 0, False, start
    with ResourceMonitor() as mon:
        t0 = time.perf_counter()
        while step < cfg.steps:
            idx = batcher(step)
            rng = np.random.default_rng([cfg.seed, 7, step])
            x = light_augment(store.assets.read(assets[idx], rows[idx]), cfg.crop_pad, cfg.flip, rng)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            model.train()
            logits, _ = model(to_tensor(x, mean, std, device))
            loss = F.cross_entropy(logits, torch.from_numpy(labels[idx]).to(device), label_smoothing=cfg.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running, count, step = running + loss.item(), count + 1, step + 1
            if not math.isfinite(running):
                raise ValidationError(f"training diverged at step {step}; lower the learning rate")
            last = step == cfg.steps
            if step % cfg.eval_every == 0 or last:
                m = evaluate(model, store, val, mean, std, classes)
                history.append({"step": step, "epoch": round(step / batcher.per_epoch, 2), "train_loss": running / count,
                                "val_loss": m["loss"], "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"], "lr": lr_at(step - 1)})
                running, count = 0.0, 0
                if m["macro_f1"] > best:
                    best, bad = m["macro_f1"], 0
                    _atomic_save(model.state_dict(), out / "best.pt")
                else:
                    bad += 1
                if progress:
                    progress({"run": key, "steps": cfg.steps, **history[-1]})
                stopped = bool(cfg.early_stop_patience and bad >= cfg.early_stop_patience)
            if stopped:
                break
            # Checkpoints fall only on evaluation points, so the running-loss average never spans one.
            if not last and step % cfg.eval_every == 0 and step % cfg.checkpoint_every == 0 or step == stop_at:
                _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "history": history,
                              "best": best, "bad": bad, "seconds": spent + time.perf_counter() - t0}, ckpt)
            if step == stop_at:
                raise KeyboardInterrupt("stopped on request")
        total = spent + time.perf_counter() - t0
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    result = {
        "run": key, "version": version.id, "root": version.root, "config": cfg.model_dump(), "classes": version.classes,
        "train_size": frame.height, "parameters": sum(p.numel() for p in model.parameters()), "device": str(device),
        "mean": mean, "std": std, "history": history, "steps_done": step, "early_stopped": stopped,
        "samples_seen": step * batcher.size, "val": evaluate(model, store, val, mean, std, classes),
        "resources": {**mon.summary(), "seconds": round(total, 3),
                      "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.type == "cuda" else None},
    }
    write_json(done, result)
    ckpt.unlink(missing_ok=True)
    return Trained(out, result, False)


def load_model(run: Trained, shape: list[int]) -> nn.Module:
    cfg = TrainConfig(**run.result["config"])
    model = build(cfg, shape, len(run.result["classes"])).to(device_of(cfg))
    model.load_state_dict(torch.load(run.dir / "best.pt", map_location=device_of(cfg), weights_only=True))
    return model.eval()


def test_metrics(store: VersionStore, version: Version, run: Trained) -> dict[str, Any]:
    """Score the test split. Cached beside the run; never read by the evolution loop."""
    path = run.dir / "test.json"
    if not path.is_file():
        r = run.result
        write_json(path, evaluate(load_model(run, version.shape), store, store.split(version.id, "test"),
                                  r["mean"], r["std"], len(version.classes)))
    return read_json(path)


test_metrics.__test__ = False  # type: ignore[attr-defined]  # not a pytest test
