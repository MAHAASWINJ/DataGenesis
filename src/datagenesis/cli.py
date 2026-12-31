"""Command line: ``dg --help``."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import typer

from .config import BenchmarkConfig, EvolutionConfig, TrainConfig, load_yaml, settings
from .errors import DataGenesisError
from .logs import configure

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Closed-loop training-dataset evolution.")


def _print(obj) -> None:
    typer.echo(json.dumps(obj, indent=1, default=str))


@app.callback()
def _setup() -> None:
    configure(settings().log_level, settings().log_json)


@app.command("init-db")
def init_db() -> None:
    """Create or upgrade the database."""
    from .db.session import migrate

    migrate()


@app.command()
def download(name: str) -> None:
    """Download a public dataset (fashion_mnist, cifar10, cifar100, tiny_imagenet) and verify its checksum."""
    from .data.sources import download as get

    get(name, settings().home / "raw")


@app.command("import")
def import_(kind: str = typer.Argument(help="digits, fashion_mnist, cifar10, cifar100, tiny_imagenet, folder, huggingface"),
            name: str = "", path: Path | None = None, image_size: int = 32, grayscale: bool = False, limit: int = 0) -> None:
    """Import, validate and split a dataset; creates its root version."""
    from .service import import_dataset

    v = import_dataset(kind, name, path, image_size=image_size, grayscale=grayscale, limit=limit)
    _print({"version": v.id, "counts": v.counts, "issues": v.info["issues"]})


@app.command()
def profile(version: str) -> None:
    """Statistics of one dataset version."""
    from .data.profile import profile as p
    from .service import store

    _print({k: v for k, v in p(store(), version).items() if k != "issues"})


@app.command()
def verify(version: str) -> None:
    """Re-hash a version's manifest and pixels."""
    from .service import store

    store().verify(version)
    typer.echo("ok")


@app.command()
def train(version: str, config: Path | None = None, test: bool = False) -> None:
    """Train on a dataset version."""
    from .service import train_version

    r = train_version(version, load_yaml(config, TrainConfig) if config else TrainConfig(), test=test)
    _print({"experiment": r["run"], "val": {k: r["val"][k] for k in ("accuracy", "macro_f1")},
            "test": {k: r["test"][k] for k in ("accuracy", "macro_f1")} if test else None, "resources": r["resources"]})


@app.command()
def evolve(dataset: str, config: Path | None = None) -> None:
    """Run (or resume) dataset evolution."""
    from .service import evolve_dataset

    s = evolve_dataset(dataset, load_yaml(config, EvolutionConfig) if config else EvolutionConfig())
    _print({"run": s["run"], "head": s["head"], "stop_reason": s["stop_reason"], "final": s["final"],
            "test": {k: s["test"][k] for k in ("accuracy", "macro_f1")},
            "rounds": [{k: r[k] for k in ("round", "accepted", "train_size", "val_macro_f1")} for r in s["rounds"]]})


@app.command()
def rollback(dataset: str, version: str) -> None:
    """Point a dataset at an earlier version. Nothing is deleted."""
    from .service import set_head

    set_head(dataset, version)


@app.command()
def benchmark(config: Path) -> None:
    """Run (or resume) a benchmark and write its report."""
    from .service import run_benchmark

    r = run_benchmark(load_yaml(config, BenchmarkConfig))
    typer.echo((Path(r["path"]) / "report.md").read_text(encoding="utf-8"))


@app.command()
def tune(config: Path, trials: int = 20, seed: int = 1000) -> None:
    """Tune ADEA's prior weights on validation data, on a seed the benchmark does not use."""
    from .benchmark.runner import tune as t
    from .service import get_dataset, store

    c = load_yaml(config, BenchmarkConfig)
    st = store()
    _print(t(st, st.get(get_dataset(c.dataset).root_version), c, settings().home, trials, seed))


@app.command()
def export(version: str, out: Path, fmt: str = typer.Option("webdataset", help="webdataset or parquet")) -> None:
    """Write a version as WebDataset or Parquet shards."""
    from .data.export import export as e
    from .service import store

    for f in e(store(), version, out, fmt):
        typer.echo(f)


@app.command()
def worker() -> None:
    """Run queued jobs."""
    from .jobs import work

    work()


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, with_worker: bool = True) -> None:
    """Serve the API and the built dashboard, with a worker process beside it."""
    import uvicorn

    from .db.session import migrate

    migrate()
    child = subprocess.Popen([sys.executable, "-m", "datagenesis.cli", "worker"]) if with_worker else None
    try:
        uvicorn.run("datagenesis.api.app:app", host=host, port=port)
    finally:
        if child:
            child.terminate()


def main() -> None:
    try:
        app()
    except DataGenesisError as e:
        typer.echo(f"error: {e}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
