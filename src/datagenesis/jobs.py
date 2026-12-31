"""Durable background jobs: a database queue and one worker process.

A job whose worker died is found by its stale heartbeat and queued again. Because every operation is resumable
or cached, running it again continues the work instead of repeating it.
"""

from __future__ import annotations

import shutil
import threading
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import or_, select, update

from .config import BenchmarkConfig, EvolutionConfig, TrainConfig, settings
from .db.models import Job, now
from .db.session import session
from .errors import DataGenesisError, NotFoundError, ValidationError
from .logs import get

log = get(__name__)
KINDS = ("import", "train", "evolve", "benchmark")
STALE = timedelta(seconds=60)
MAX_ATTEMPTS = 3


class Cancelled(Exception):
    pass


def submit(kind: str, payload: dict[str, Any]) -> int:
    if kind not in KINDS:
        raise ValidationError(f"unknown job kind {kind!r}")
    with session() as s:
        job = Job(kind=kind, payload=payload)
        s.add(job)
        s.flush()
        return job.id


def cancel(job_id: int) -> None:
    with session() as s:
        job = s.get(Job, job_id)
        if not job:
            raise NotFoundError(f"job {job_id} not found")
        if job.status == "queued":
            job.status = "cancelled"
        elif job.status == "running":
            job.status = "cancelling"
        else:
            raise ValidationError(f"job {job_id} is already {job.status}")


def recover() -> int:
    """Re-queue jobs whose worker stopped responding."""
    with session() as s:
        stale = s.scalars(select(Job).where(Job.status.in_(["running", "cancelling"]),
                                            or_(Job.heartbeat.is_(None), Job.heartbeat < now() - STALE))).all()
        for j in stale:
            if j.status == "cancelling":
                j.status = "cancelled"
            elif j.attempts >= MAX_ATTEMPTS:
                j.status, j.error = "failed", f"worker stopped responding {j.attempts} times"
            else:
                j.status = "queued"
        return len(stale)


def claim() -> Job | None:
    with session() as s:
        jid = s.scalar(select(Job.id).where(Job.status == "queued").order_by(Job.id).limit(1))
        if jid is None:
            return None
        # The status test in the UPDATE makes the claim atomic even with several workers.
        got = s.execute(update(Job).where(Job.id == jid, Job.status == "queued")
                        .values(status="running", heartbeat=now(), attempts=Job.attempts + 1))
        if got.rowcount != 1:  # type: ignore[attr-defined]
            return None
        s.expire_all()
        return s.get(Job, jid)


def _execute(job: Job, progress) -> dict[str, Any]:
    from . import service

    p = job.payload
    if job.kind == "import":
        folder = Path(p["path"]) if p.get("path") else None
        try:
            v = service.import_dataset(p["kind"], p.get("name", ""), folder, image_size=p.get("image_size", 32),
                                       grayscale=p.get("grayscale", False), limit=p.get("limit", 0))
        finally:
            uploads = (settings().home / "uploads").resolve()
            if folder and folder.resolve().is_relative_to(uploads):
                shutil.rmtree(folder, ignore_errors=True)
        return {"version": v.id, "counts": v.counts}
    if job.kind == "train":
        r = service.train_version(p["version"], TrainConfig(**p["config"]), progress)
        return {"experiment": r["run"], "val_macro_f1": r["val"]["macro_f1"]}
    if job.kind == "evolve":
        st = service.evolve_dataset(p["dataset"], EvolutionConfig(**p["config"]), progress)
        return {"run": st["run"], "head": st["head"], "test_macro_f1": st["test"]["macro_f1"]}
    r = service.run_benchmark(BenchmarkConfig(**p["config"]), progress)
    return {"name": r["name"], "complete": r["complete"]}


def run_one() -> bool:
    """Claim and run one job. Returns False when the queue is empty."""
    job = claim()
    if job is None:
        return False
    log.info("job started", job=job.id, kind=job.kind, attempt=job.attempts)
    stop = threading.Event()
    cancelled = threading.Event()

    def beat() -> None:
        while not stop.wait(5):
            try:
                with session() as s:
                    s.execute(update(Job).where(Job.id == job.id).values(heartbeat=now()))
                    if s.scalar(select(Job.status).where(Job.id == job.id)) == "cancelling":
                        cancelled.set()
            except Exception as e:
                log.warning("heartbeat failed", error=str(e))

    def progress(d: dict[str, Any]) -> None:
        if cancelled.is_set():
            raise Cancelled
        with session() as s:
            s.execute(update(Job).where(Job.id == job.id).values(progress=d))

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    values: dict[str, Any]
    try:
        values = {"status": "finished", "result": _execute(job, progress), "error": None}
    except Cancelled:
        values = {"status": "cancelled"}
    except DataGenesisError as e:
        values = {"status": "failed", "error": str(e)}
    except Exception as e:
        log.error("job crashed", job=job.id, exc_info=True)
        values = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
    finally:
        stop.set()
        thread.join()
    with session() as s:
        s.execute(update(Job).where(Job.id == job.id).values(**values))
    log.info("job ended", job=job.id, status=values["status"])
    return True


def work(poll: float = 1.0) -> None:
    log.info("worker ready")
    while True:
        recover()
        if not run_one():
            time.sleep(poll)
