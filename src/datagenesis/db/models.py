"""Relational metadata. Pixels, manifests and per-sample signals live in files, not here."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON, datetime: DateTime(timezone=True)}


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    source: Mapped[str] = mapped_column(String(50))
    root_version: Mapped[str] = mapped_column(String(32))
    head_version: Mapped[str] = mapped_column(String(32))
    created: Mapped[datetime] = mapped_column(default=now)


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    dataset: Mapped[str] = mapped_column(String(200), index=True)
    parent: Mapped[str | None] = mapped_column(ForeignKey("dataset_versions.id"))
    root: Mapped[str] = mapped_column(String(32), index=True)
    kind: Mapped[str] = mapped_column(String(40))
    train_size: Mapped[int] = mapped_column(Integer)
    counts: Mapped[dict[str, Any]]
    checksum: Mapped[str] = mapped_column(String(64))
    info: Mapped[dict[str, Any]]
    created: Mapped[datetime] = mapped_column(default=now)


class Experiment(Base):
    """One training run. The id is the fingerprint of its data and configuration."""

    __tablename__ = "experiments"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    version: Mapped[str] = mapped_column(ForeignKey("dataset_versions.id"), index=True)
    status: Mapped[str] = mapped_column(String(20), default="running")
    arch: Mapped[str] = mapped_column(String(40), default="")
    val_macro_f1: Mapped[float | None] = mapped_column(Float)
    val_accuracy: Mapped[float | None] = mapped_column(Float)
    history: Mapped[list[Any]] = mapped_column(default=list)
    result: Mapped[dict[str, Any] | None]
    test: Mapped[dict[str, Any] | None]
    created: Mapped[datetime] = mapped_column(default=now)


class EvolutionRun(Base):
    __tablename__ = "evolution_runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    root: Mapped[str] = mapped_column(ForeignKey("dataset_versions.id"), index=True)
    strategy: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(20))
    head: Mapped[str | None] = mapped_column(String(32))
    config: Mapped[dict[str, Any]]
    test: Mapped[dict[str, Any] | None]
    final: Mapped[dict[str, Any] | None]
    stop_reason: Mapped[str | None] = mapped_column(String(100))
    created: Mapped[datetime] = mapped_column(default=now)


class EvolutionRound(Base):
    __tablename__ = "evolution_rounds"
    __table_args__ = (UniqueConstraint("run", "round"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    run: Mapped[str] = mapped_column(ForeignKey("evolution_runs.id", ondelete="CASCADE"), index=True)
    round: Mapped[int] = mapped_column(Integer)
    version: Mapped[str] = mapped_column(ForeignKey("dataset_versions.id"))
    experiment: Mapped[str] = mapped_column(ForeignKey("experiments.id"))
    accepted: Mapped[bool]
    val_macro_f1: Mapped[float] = mapped_column(Float)
    data: Mapped[dict[str, Any]]


class Benchmark(Base):
    __tablename__ = "benchmarks"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64), unique=True)
    dataset: Mapped[str] = mapped_column(String(200))
    complete: Mapped[bool] = mapped_column(default=False)
    report: Mapped[dict[str, Any]]
    created: Mapped[datetime] = mapped_column(default=now)


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(30))
    payload: Mapped[dict[str, Any]]
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)
    progress: Mapped[dict[str, Any]] = mapped_column(default=dict)
    result: Mapped[dict[str, Any] | None]
    error: Mapped[str | None] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(default=0)
    heartbeat: Mapped[datetime | None]
    created: Mapped[datetime] = mapped_column(default=now)
