"""Optional MLflow mirror of finished experiments. DataGenesis works the same with it off."""

from __future__ import annotations

from typing import Any

from .config import settings
from .logs import get

log = get(__name__)


def log_experiment(r: dict[str, Any]) -> None:
    if not settings().mlflow_enabled:
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(settings().tracking_uri)
        exp = mlflow.get_experiment_by_name("datagenesis")
        eid = exp.experiment_id if exp else mlflow.create_experiment(
            "datagenesis", artifact_location=(settings().home / "mlartifacts").resolve().as_uri())
        with mlflow.start_run(experiment_id=eid, run_name=r["run"], tags={"dataset_version": r["version"], "dataset_root": r["root"]}):
            mlflow.log_params({**r["config"], "train_size": r["train_size"]})
            for h in r["history"]:
                mlflow.log_metrics({k: h[k] for k in ("train_loss", "val_loss", "val_accuracy", "val_macro_f1")}, step=h["step"])
            mlflow.log_metric("train_seconds", r["resources"]["seconds"])
            mlflow.log_dict(r, "result.json")
    except Exception as e:      # a tracking outage must not lose a finished training run
        log.warning("mlflow logging failed", error=str(e))
