"""Use cases shared by the command line, the job worker and the API. Keeps files and database in step."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import select

from . import tracking
from .config import BenchmarkConfig, EvolutionConfig, TrainConfig, settings
from .data.sources import open_source
from .data.versions import Version, VersionStore
from .db.models import Benchmark, Dataset, DatasetVersion, EvolutionRound, EvolutionRun, Experiment
from .db.session import session
from .errors import NotFoundError, ValidationError

Progress = Callable[[dict[str, Any]], None]


def store() -> VersionStore:
    return VersionStore(settings().home)


def _save_version(v: dict[str, Any]) -> None:
    with session() as s:
        if s.get(DatasetVersion, v["id"]):
            return
    if v["parent"]:
        _save_version(store().get(v["parent"]).__dict__)
    with session() as s:
        s.add(DatasetVersion(id=v["id"], dataset=v["dataset"], parent=v["parent"], root=v["root"], kind=v["kind"],
                             train_size=v["counts"]["train"], counts=v["counts"], checksum=v["checksum"], info=v["info"]))


def _save_experiment(r: dict[str, Any]) -> None:
    with session() as s:
        e = s.get(Experiment, r["run"]) or Experiment(id=r["run"], version=r["version"])
        if e.status == "finished":
            return
        e.status, e.arch, e.history, e.result = "finished", r["config"]["arch"], r["history"], r
        e.val_macro_f1, e.val_accuracy = r["val"]["macro_f1"], r["val"]["accuracy"]
        s.add(e)
    tracking.log_experiment(r)


def recorder(progress: Progress | None = None) -> Callable[[str, dict[str, Any]], None]:
    """An evolution hook that writes each event to the database."""

    def hook(kind: str, d: dict[str, Any]) -> None:
        if kind == "version":
            _save_version(d)
        elif kind == "progress":
            with session() as s:
                e = s.get(Experiment, d["run"]) or Experiment(id=d["run"], version=d["version"])
                point = {k: v for k, v in d.items() if k not in ("run", "version", "steps")}
                e.history = [h for h in e.history or [] if h["step"] < d["step"]] + [point]
                s.add(e)
            if progress:
                progress(d)
        elif kind == "trained":
            _save_experiment(d)
        elif kind == "state":
            _save_run(d)

    return hook


def _save_run(d: dict[str, Any]) -> None:
    with session() as s:
        run = s.get(EvolutionRun, d["run"]) or EvolutionRun(id=d["run"], root=d["root"])
        run.strategy, run.status, run.head, run.config = d["config"]["strategy"], d["status"], d["head"], d["config"]
        run.test, run.final, run.stop_reason = d.get("test"), d.get("final"), d.get("stop_reason")
        s.add(run)
        s.flush()
        have = set(s.scalars(select(EvolutionRound.round).where(EvolutionRound.run == d["run"])))
        for r in d["rounds"]:
            if r["round"] not in have:
                s.add(EvolutionRound(run=d["run"], round=r["round"], version=r["version"], experiment=r["experiment"],
                                     accepted=r["accepted"], val_macro_f1=r["val_macro_f1"], data=r))
        if d.get("test"):
            last = next(r for r in d["rounds"] if r["version"] == d["head"])
            e = s.get(Experiment, last["experiment"])
            if e:
                e.test = d["test"]


def get_dataset(name: str) -> Dataset:
    with session() as s:
        d = s.scalar(select(Dataset).where(Dataset.name == name))
    if not d:
        raise NotFoundError(f"dataset {name!r} not found")
    return d


def import_dataset(kind: str, name: str = "", path: Path | None = None, *, image_size: int = 32, grayscale: bool = False,
                   seed: int = 0, val: float = 0.1, test: float = 0.15, probe: float = 0.05, limit: int = 0) -> Version:
    from .data.ingest import ingest

    st = store()
    src = open_source(kind, settings().home / "raw", path=path, name=name, image_size=image_size, grayscale=grayscale)
    label = name or src.name
    with session() as s:
        existing = s.scalar(select(Dataset).where(Dataset.name == label))
    v = ingest(st, src, seed=seed, val=val, test=test, probe=probe, limit=limit)
    if existing and existing.root_version != v.id:
        raise ValidationError(f"dataset {label!r} already exists with different content; choose another name")
    _save_version(v.__dict__)
    if not existing:
        with session() as s:
            s.add(Dataset(name=label, source=kind, root_version=v.id, head_version=v.id))
    return v


def train_version(vid: str, cfg: TrainConfig, progress: Progress | None = None, test: bool = False) -> dict[str, Any]:
    from .ml import engine

    st = store()
    v = st.get(vid)
    hook = recorder(progress)
    hook("version", v.__dict__)
    t = engine.train(st, v, cfg, settings().home / "runs", lambda p: hook("progress", {"version": vid, **p}))
    hook("trained", t.result)
    if test:
        m = engine.test_metrics(st, v, t)
        with session() as s:
            e = s.get(Experiment, t.result["run"])
            assert e is not None
            e.test = m
        return {**t.result, "test": m}
    return t.result


def evolve_dataset(name: str, cfg: EvolutionConfig, progress: Progress | None = None) -> dict[str, Any]:
    from .evolution.engine import evolve

    d = get_dataset(name)
    st = store()
    state = evolve(st, st.get(d.root_version), cfg, settings().home, recorder(progress))
    set_head(name, state["head"])
    return state


def set_head(name: str, vid: str) -> None:
    """Point a dataset at any of its versions. Rolling back is this: nothing is ever deleted."""
    v = store().get(vid)
    d = get_dataset(name)
    if v.root != d.root_version:
        raise ValidationError(f"version {vid} does not belong to dataset {name!r}")
    _save_version(v.__dict__)
    with session() as s:
        row = s.get(Dataset, d.id)
        assert row is not None
        row.head_version = vid


def run_benchmark(cfg: BenchmarkConfig, progress: Progress | None = None) -> dict[str, Any]:
    from .benchmark import runner

    st = store()
    base = st.get(get_dataset(cfg.dataset).root_version)
    result = runner.run(st, base, cfg, settings().home, recorder(), progress)
    with session() as s:
        b = s.scalar(select(Benchmark).where(Benchmark.name == cfg.name)) or Benchmark(name=cfg.name)
        b.dataset, b.complete, b.report = cfg.dataset, result["complete"], result
        s.add(b)
    return result
