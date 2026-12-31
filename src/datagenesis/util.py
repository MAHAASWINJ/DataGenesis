"""Small helpers shared across layers: hashing, atomic writes, resource sampling."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import psutil


def digest(obj: Any, length: int = 16) -> str:
    """Stable hash of any JSON-serialisable object."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(raw).hexdigest()[:length]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def replace(tmp: Path, path: Path) -> None:
    """os.replace, retried: Windows antivirus can hold a new file open for a moment."""
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.05 * (attempt + 1))


def write_json(path: Path, obj: Any) -> None:
    """Write atomically so that an interruption never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    replace(tmp, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


class ResourceMonitor:
    """Samples this process's CPU use and resident memory from a background thread."""

    def __init__(self, interval: float = 0.5) -> None:
        self.interval = interval
        self.cpu: list[float] = []
        self.peak_rss = 0
        self._stop = threading.Event()
        self._proc = psutil.Process()

    def __enter__(self) -> ResourceMonitor:
        self._wall, self._cpu0 = time.perf_counter(), time.process_time()
        self._proc.cpu_percent()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.cpu.append(self._proc.cpu_percent() / (psutil.cpu_count() or 1))
            self.peak_rss = max(self.peak_rss, self._proc.memory_info().rss)

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self.seconds = time.perf_counter() - self._wall
        self.cpu_seconds = time.process_time() - self._cpu0
        self.peak_rss = max(self.peak_rss, self._proc.memory_info().rss)

    def summary(self) -> dict[str, float]:
        cpu = sum(self.cpu) / len(self.cpu) if self.cpu else 0.0
        return {
            "seconds": round(self.seconds, 3),
            "cpu_seconds": round(self.cpu_seconds, 3),
            "cpu_percent": round(cpu, 1),
            "peak_rss_mb": round(self.peak_rss / 2**20, 1),
        }
