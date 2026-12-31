"""HTTP API. Reads are served here; anything heavy becomes a job for the worker process.

There is no authentication: the server is for one user and binds to 127.0.0.1 by default.
"""

from __future__ import annotations

import io
import shutil
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import polars as pl
from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from PIL import Image
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from .. import __version__, jobs, service
from ..config import BenchmarkConfig, EvolutionConfig, TrainConfig, settings
from ..data.sources import DOWNLOADS, extract_zip
from ..db.models import Benchmark, Dataset, DatasetVersion, EvolutionRound, EvolutionRun, Experiment, Job
from ..db.session import session
from ..errors import DataGenesisError, IntegrityError, NotFoundError

app = FastAPI(title="DataGenesis", version=__version__, description="Closed-loop training-dataset evolution")
app.add_middleware(CORSMiddleware, allow_origins=settings().cors_origins, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.exception_handler(DataGenesisError)
def _domain_error(_: Request, e: DataGenesisError) -> JSONResponse:
    code = 404 if isinstance(e, NotFoundError) else 409 if isinstance(e, IntegrityError) else 422
    return JSONResponse({"detail": str(e)}, code)


def row(x: Any, *skip: str) -> dict[str, Any]:
    return {c.key: getattr(x, c.key) for c in x.__table__.columns if c.key not in skip}


Limit = Annotated[int, Query(ge=1, le=500)]
Offset = Annotated[int, Query(ge=0)]


class ImportRequest(BaseModel):
    kind: Literal["digits", "fashion_mnist", "cifar10", "cifar100", "tiny_imagenet"]
    limit: int = Field(0, ge=0)


class TrainRequest(BaseModel):
    version: str
    config: TrainConfig = TrainConfig()


class EvolveRequest(BaseModel):
    dataset: str
    config: EvolutionConfig = EvolutionConfig()


class RollbackRequest(BaseModel):
    version: str


@app.get("/api/health")
def health() -> dict[str, Any]:
    with session() as s:
        s.execute(select(1))
    return {"status": "ok", "version": __version__}


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    with session() as s:
        count = lambda m: s.scalar(select(func.count()).select_from(m))  # noqa: E731
        latest = s.scalars(select(Experiment).where(Experiment.status == "finished").order_by(Experiment.created.desc()).limit(1)).first()
        runs = s.scalars(select(EvolutionRun).order_by(EvolutionRun.created.desc()).limit(8)).all()
        return {
            "datasets": count(Dataset), "versions": count(DatasetVersion), "experiments": count(Experiment),
            "evolution_rounds": s.scalar(select(func.count()).select_from(EvolutionRound).where(EvolutionRound.round > 0)),
            "evolution_runs": count(EvolutionRun), "benchmarks": count(Benchmark),
            "latest": row(latest, "result", "history") if latest else None,
            "recent_runs": [row(r, "config") for r in runs],
            "active_jobs": s.scalar(select(func.count()).select_from(Job).where(Job.status.in_(["queued", "running"]))),
        }


# -- datasets --------------------------------------------------------------------------------------------------
@app.get("/api/sources")
def sources() -> list[dict[str, Any]]:
    raw = settings().home / "raw"
    out: list[dict[str, Any]] = [{"kind": "digits", "ready": True, "mb": 0}]
    return out + [{"kind": k, "ready": all((raw / k / d.file).is_file() for d in files), "mb": sum(d.mb for d in files)}
                  for k, files in DOWNLOADS.items()]


@app.get("/api/datasets")
def datasets() -> list[dict[str, Any]]:
    with session() as s:
        return [row(d) for d in s.scalars(select(Dataset).order_by(Dataset.id))]


@app.post("/api/datasets/import", status_code=202)
def import_dataset(req: ImportRequest) -> dict[str, int]:
    return {"job": jobs.submit("import", req.model_dump())}


@app.post("/api/datasets/upload", status_code=202)
def upload(file: Annotated[UploadFile, File()], name: Annotated[str, Form(pattern=r"^[A-Za-z0-9_-]{1,64}$")],
           image_size: Annotated[int, Form(ge=16, le=128)] = 32, grayscale: Annotated[bool, Form()] = False) -> dict[str, int]:
    """A zip of class folders, optionally below train/val/test folders."""
    folder = settings().home / "uploads" / uuid.uuid4().hex
    folder.mkdir(parents=True)
    try:
        limit, size = settings().max_upload_mb << 20, 0
        with open(folder / "upload.zip", "wb") as f:
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    raise service.ValidationError(f"upload is larger than {settings().max_upload_mb} MB")
                f.write(chunk)
        (folder / "data").mkdir()
        try:
            extract_zip(folder / "upload.zip", folder / "data")
        except (OSError, RuntimeError, ValueError, __import__("zipfile").BadZipFile) as e:
            raise service.ValidationError(f"not a readable zip file: {e}") from e
        (folder / "upload.zip").unlink()
        return {"job": jobs.submit("import", {"kind": "folder", "name": name, "path": str(folder / "data"),
                                               "image_size": image_size, "grayscale": grayscale})}
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


@app.get("/api/datasets/{name}/versions")
def versions(name: str) -> list[dict[str, Any]]:
    d = service.get_dataset(name)
    with session() as s:
        rows = s.scalars(select(DatasetVersion).where(DatasetVersion.root == d.root_version).order_by(DatasetVersion.created))
        return [{**row(v), "head": v.id == d.head_version} for v in rows]


@app.post("/api/datasets/{name}/rollback")
def rollback(name: str, req: RollbackRequest) -> dict[str, str]:
    service.set_head(name, req.version)
    return {"head": req.version}


@app.get("/api/versions/{vid}")
def version(vid: str) -> dict[str, Any]:
    st = service.store()
    return {**st.get(vid).__dict__, "lineage": [{"id": v.id, "kind": v.kind, "train_size": v.counts["train"]} for v in st.lineage(vid)]}


@app.get("/api/versions/{vid}/profile")
def version_profile(vid: str) -> dict[str, Any]:
    from ..data.profile import profile

    return profile(service.store(), vid)


@app.post("/api/versions/{vid}/verify")
def verify(vid: str) -> dict[str, str]:
    service.store().verify(vid)
    return {"status": "ok"}


@app.get("/api/versions/{vid}/samples")
def samples(vid: str, split: Literal["train", "probe", "val", "test"] = "train", label: int | None = None,
            origin: Literal["original", "duplicate", "synthetic"] | None = None, duplicates: bool = False,
            limit: Limit = 48, offset: Offset = 0) -> dict[str, Any]:
    f = service.store().split(vid, split)
    if label is not None:
        f = f.filter(pl.col("label") == label)
    if origin:
        f = f.filter(pl.col("origin") == origin)
    if duplicates:
        f = f.filter(pl.col("sha").is_duplicated()).sort("sha", "sample_id")
    return {"total": f.height, "items": f.slice(offset, limit).drop("asset", "row").to_dicts()}


@app.get("/api/versions/{vid}/images/{sample_id}")
def image(vid: str, sample_id: str) -> Response:
    st = service.store()
    v = st.get(vid)
    for source in dict.fromkeys((vid, v.root)):
        f = pl.scan_parquet(st.dir / source / "manifest.parquet").filter(pl.col("sample_id") == sample_id).collect()
        if f.height:
            img = st.images(f)[0]
            buf = io.BytesIO()
            Image.fromarray(img[..., 0] if img.shape[2] == 1 else img).save(buf, "PNG")
            return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "public, max-age=31536000, immutable"})
    raise NotFoundError(f"sample {sample_id} not found")


@app.get("/api/compare")
def compare(a: str, b: str) -> dict[str, Any]:
    return service.store().compare(a, b)


# -- experiments -----------------------------------------------------------------------------------------------
@app.get("/api/experiments")
def experiments(limit: Limit = 100, offset: Offset = 0) -> list[dict[str, Any]]:
    with session() as s:
        out = []
        for e in s.scalars(select(Experiment).order_by(Experiment.created.desc()).limit(limit).offset(offset)):
            r = e.result or {}
            out.append({**row(e, "result", "history", "test"), "test_macro_f1": (e.test or {}).get("macro_f1"),
                        "train_size": r.get("train_size"), "seconds": r.get("resources", {}).get("seconds")})
        return out


@app.get("/api/experiments/{eid}")
def experiment(eid: str) -> dict[str, Any]:
    with session() as s:
        e = s.get(Experiment, eid)
        if not e:
            raise NotFoundError(f"experiment {eid} not found")
        return row(e)


@app.post("/api/experiments", status_code=202)
def start_training(req: TrainRequest) -> dict[str, int]:
    service.store().get(req.version)
    return {"job": jobs.submit("train", req.model_dump())}


# -- evolution -------------------------------------------------------------------------------------------------
@app.get("/api/evolutions")
def evolutions(dataset: str | None = None, limit: Limit = 100) -> list[dict[str, Any]]:
    q = select(EvolutionRun).order_by(EvolutionRun.created.desc()).limit(limit)
    if dataset:
        q = q.where(EvolutionRun.root == service.get_dataset(dataset).root_version)
    with session() as s:
        return [row(r) for r in s.scalars(q)]


@app.post("/api/evolutions", status_code=202)
def start_evolution(req: EvolveRequest) -> dict[str, int]:
    service.get_dataset(req.dataset)
    return {"job": jobs.submit("evolve", req.model_dump())}


@app.get("/api/evolutions/{rid}")
def evolution(rid: str) -> dict[str, Any]:
    with session() as s:
        r = s.get(EvolutionRun, rid)
        if not r:
            raise NotFoundError(f"evolution {rid} not found")
        rounds = s.scalars(select(EvolutionRound).where(EvolutionRound.run == rid).order_by(EvolutionRound.round))
        return {**row(r), "rounds": [x.data for x in rounds]}


SIGNALS = ["uncertainty", "difficulty", "diversity", "rarity", "redundancy", "noise", "utility"]


def _signals(rid: str, n: int) -> pl.DataFrame:
    path = settings().home / "evolutions" / rid / f"round-{n:03d}" / "signals.parquet"
    if not rid.isalnum() or not path.is_file():
        raise NotFoundError("no signals for this round; random and class-balanced selection do not compute any")
    return pl.read_parquet(path)


@app.get("/api/evolutions/{rid}/rounds/{n}/analysis")
def analysis(rid: str, n: int) -> dict[str, Any]:
    """Histograms of each signal over the pool, split into selected and other candidates."""
    f = _signals(rid, n)
    out: dict[str, Any] = {"pool": f.height, "histograms": {}, "reasons": dict(f.group_by("reason").len().iter_rows())}
    picked = (f["reason"] == "selected").to_numpy()
    other = ~picked & (f["reason"] != "already in dataset").to_numpy()
    for name in SIGNALS:
        if name in f.columns:
            x = f[name].to_numpy()
            finite = x[np.isfinite(x)]
            edges = np.linspace(min(0.0, float(finite.min())), max(1.0 if name != "utility" else float(finite.max()), 1e-6), 21)
            hist = lambda m, x=x, edges=edges: np.histogram(x[m & np.isfinite(x)], edges)[0].tolist()  # noqa: E731
            out["histograms"][name] = {"edges": edges.round(3).tolist(), "selected": hist(picked), "other": hist(other)}
    clusters = f.group_by("cluster").agg(pl.len().alias("pool"), (pl.col("reason") == "already in dataset").sum().alias("in_dataset"),
                                         (pl.col("reason") == "selected").sum().alias("selected")).sort("pool", descending=True)
    out["clusters"] = clusters.head(40).to_dicts()
    return out


@app.get("/api/evolutions/{rid}/rounds/{n}/samples")
def round_samples(rid: str, n: int, reason: str | None = None, 
                  sort: Literal["utility", "noise", "uncertainty", "difficulty", "redundancy"] = "noise",
                  limit: Limit = 48, offset: Offset = 0) -> dict[str, Any]:
    f = _signals(rid, n)
    if reason:
        f = f.filter(pl.col("reason") == reason)
    if sort in f.columns:
        f = f.with_columns(pl.col(sort).fill_nan(None)).sort(sort, descending=True, nulls_last=True)
    if "utility" in f.columns:
        f = f.with_columns(pl.col("utility").fill_nan(None))       # JSON has no NaN
    return {"total": f.height, "items": f.slice(offset, limit).to_dicts()}


# -- benchmarks ------------------------------------------------------------------------------------------------
@app.get("/api/benchmarks")
def benchmarks() -> list[dict[str, Any]]:
    with session() as s:
        return [row(b, "report") for b in s.scalars(select(Benchmark).order_by(Benchmark.created.desc()))]


@app.post("/api/benchmarks", status_code=202)
def start_benchmark(cfg: BenchmarkConfig) -> dict[str, int]:
    service.get_dataset(cfg.dataset)
    return {"job": jobs.submit("benchmark", {"config": cfg.model_dump()})}


@app.get("/api/benchmarks/{name}")
def benchmark(name: str) -> dict[str, Any]:
    with session() as s:
        b = s.scalar(select(Benchmark).where(Benchmark.name == name))
        if not b:
            raise NotFoundError(f"benchmark {name} not found")
        return b.report


@app.get("/api/benchmarks/{name}/report", response_class=PlainTextResponse)
def benchmark_report(name: str) -> PlainTextResponse:
    from ..benchmark.runner import markdown

    return PlainTextResponse(markdown(benchmark(name)), media_type="text/markdown",
                             headers={"Content-Disposition": f'attachment; filename="{name}.md"'})


# -- jobs ------------------------------------------------------------------------------------------------------
@app.get("/api/jobs")
def job_list(limit: Limit = 50) -> list[dict[str, Any]]:
    with session() as s:
        return [row(j) for j in s.scalars(select(Job).order_by(Job.id.desc()).limit(limit))]


@app.get("/api/jobs/{job_id}")
def job(job_id: int) -> dict[str, Any]:
    with session() as s:
        j = s.get(Job, job_id)
        if not j:
            raise NotFoundError(f"job {job_id} not found")
        return row(j)


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: int) -> dict[str, str]:
    jobs.cancel(job_id)
    return {"status": "cancelling"}


# -- dashboard -------------------------------------------------------------------------------------------------
DIST = Path(__file__).resolve().parents[3] / "frontend" / "dist"


@app.get("/{path:path}", include_in_schema=False)
def dashboard(path: str) -> Response:
    target = (DIST / path).resolve()
    if path.startswith("api/"):
        return JSONResponse({"detail": "not found"}, 404)
    if target.is_file() and target.is_relative_to(DIST):
        return FileResponse(target)
    if (DIST / "index.html").is_file():
        return FileResponse(DIST / "index.html")
    return PlainTextResponse("The dashboard is not built. Run: cd frontend && npm install && npm run build", 404)
