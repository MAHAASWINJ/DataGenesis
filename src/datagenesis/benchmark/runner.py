"""Benchmark: every strategy and ablation, over several seeds, on identical data and training budgets.

Within one seed all variants share the same corrupted pool, starting samples, evaluation data, model
initialisation and number of gradient steps. Only the choice of samples differs. Finished cells are kept, so
an interrupted benchmark continues where it stopped.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from ..config import BenchmarkConfig, EvolutionConfig
from ..data.corrupt import corrupt, truth_path
from ..data.versions import Version, VersionStore
from ..errors import ValidationError
from ..evolution.engine import Hook, evolve
from ..logs import get
from ..ml.metrics import detection
from ..util import digest, read_json, write_json

log = get(__name__)
METRICS = ["test_accuracy", "test_macro_f1", "worst_class_recall", "train_size", "size_reduction", "noise_in_set",
           "duplicate_rate", "redundancy_reduction", "train_cpu_seconds", "select_cpu_seconds", "train_seconds", "select_seconds",
           "cpu_percent", "peak_rss_mb",
           "accuracy_per_1k_samples", "f1_gain_per_cpu_minute", "noise_precision", "noise_recall"]


def variants(cfg: BenchmarkConfig) -> dict[str, EvolutionConfig]:
    out: dict[str, EvolutionConfig] = {}
    base = cfg.evolution.model_dump()
    for s in cfg.strategies:
        out[s] = EvolutionConfig.model_validate({**base, "strategy": s})
    for a in cfg.ablations:
        d = EvolutionConfig.model_validate({**base, "strategy": "adea"}).model_dump()
        if a == "no_adaptation":
            d["adea"]["adapt"] = False
        elif a == "with_synthetic":
            d["augment"]["enabled"] = True
        elif a == "with_rollback":
            d["rollback"] = True
        else:
            d["adea"]["weights"][a.removeprefix("no_")] = 0.0
        out[f"adea_{a}"] = EvolutionConfig.model_validate(d)
    return out


def run(store: VersionStore, base: Version, cfg: BenchmarkConfig, home: Path, hook: Hook | None = None,
        progress: Callable[[dict], None] | None = None) -> dict[str, Any]:
    out = home / "benchmarks" / f"{cfg.name}-{digest([base.id, cfg.model_dump(exclude={'seeds', 'strategies', 'ablations'})], 8)}"
    plan = [(v, s) for s in cfg.seeds for v in variants(cfg)]
    for done, (name, seed) in enumerate(plan):
        cell = out / f"{name}-s{seed}.json"
        if cell.is_file():
            continue
        if progress:
            progress({"done": done, "total": len(plan), "variant": name, "seed": seed})
        root = corrupt(store, base, cfg.corruption.model_copy(update={"seed": seed}))
        if hook:
            hook("version", root.__dict__)
        e = variants(cfg)[name].model_copy(update={"seed": seed}, deep=True)
        e.train.seed = seed
        state = evolve(store, root, e, home, hook)
        write_json(cell, _cell(store, root, state, name, seed, e, home))
        log.info("cell finished", variant=name, seed=seed, done=done + 1, total=len(plan))
        write_json(out / "report.json", report(out, base, cfg))
    result = report(out, base, cfg)
    write_json(out / "report.json", result)
    (out / "report.md").write_text(markdown(result), encoding="utf-8")
    pl.DataFrame([{k: c.get(k) for k in ["variant", "seed", *METRICS]} for c in result["cells"]],
                 infer_schema_length=None).write_csv(out / "cells.csv")
    result["path"] = str(out)
    return result


def _cell(store: VersionStore, root: Version, state: dict, name: str, seed: int, cfg: EvolutionConfig, home: Path) -> dict[str, Any]:
    truth = pl.read_parquet(truth_path(store, root.id))
    train = store.split(state["head"], "train").join(truth, on="sample_id", how="left")
    final, test, rounds = state["final"], state["test"], state["rounds"]
    pool = store.split(root.id, "train")
    pool_dup = 1 - pool["sha"].n_unique() / pool.height
    # CPU time, because wall time includes sleep, paging and whatever else the machine is doing.
    seconds = final["train_cpu_seconds"] + final["select_cpu_seconds"]
    recalls = [r for r, n in zip(test["recall"], test["support"], strict=True) if n]
    cell: dict[str, Any] = {
        "variant": name, "seed": seed, "run": state["run"], "root": root.id, "head": state["head"],
        "test_accuracy": test["accuracy"], "test_macro_f1": test["macro_f1"], "recall": test["recall"],
        "worst_class_recall": min(recalls), "train_size": final["train_size"],
        "size_reduction": 1 - final["train_size"] / pool.height,
        "noise_in_set": float(train["noisy"].fill_null(False).mean() or 0.0),  # type: ignore[arg-type]
        "duplicate_rate": final["duplicate_rate"], "redundancy_reduction": 1 - final["duplicate_rate"] / pool_dup if pool_dup else None,
        **{k: final[k] for k in ("train_cpu_seconds", "select_cpu_seconds", "train_seconds", "select_seconds")},
        "cpu_percent": float(np.mean([r["cpu_percent"] for r in rounds])), "peak_rss_mb": max(r["peak_rss_mb"] for r in rounds),
        "accuracy_per_1k_samples": test["accuracy"] / final["train_size"] * 1000,
        # Validation gain over the shared starting model per minute of training and selection.
        "f1_gain_per_cpu_minute": None if name == "full" else
        (max(r["val_macro_f1"] for r in rounds if r["version"] == state["head"]) - rounds[0]["val_macro_f1"]) / seconds * 60,
        "val_curve": [r["val_macro_f1"] for r in rounds], "size_curve": [r["train_size"] for r in rounds],
        "weights": rounds[-1].get("weights"), "rollbacks": final["rollbacks"], "synthetic": final["synthetic"],
        "noise_precision": None, "noise_recall": None,
    }
    if cfg.strategy == "adea" and len(rounds) > 1:
        sig = pl.read_parquet(home / "evolutions" / state["run"] / f"round-{rounds[-1]['round']:03d}" / "signals.parquet")
        flagged = (sig["noise"] >= cfg.adea.noise_threshold).to_numpy()
        actual = sig.join(truth, on="sample_id", how="left", maintain_order="left")["noisy"].to_numpy().astype(bool)
        d = detection(flagged, actual)
        cell |= {"noise_precision": d["precision"], "noise_recall": d["recall"], "noise_flagged": d["flagged"], "noise_actual": d["actual"]}
    return cell


def summarise(values: list[float]) -> dict[str, float | int | None]:
    x = np.array(values, float)
    if len(x) < 2:
        return {"n": len(x), "mean": float(x.mean()), "std": None, "ci_low": None, "ci_high": None}
    sd = float(x.std(ddof=1))
    half = float(stats.t.ppf(0.975, len(x) - 1)) * sd / np.sqrt(len(x))
    return {"n": len(x), "mean": float(x.mean()), "std": sd, "ci_low": float(x.mean() - half), "ci_high": float(x.mean() + half)}


def report(out: Path, base: Version, cfg: BenchmarkConfig) -> dict[str, Any]:
    """Aggregate only cells that really ran. Differences are paired by seed."""
    names = list(variants(cfg))
    cells = [read_json(p) for n in names for s in cfg.seeds if (p := out / f"{n}-s{s}.json").is_file()]
    by = {n: {c["seed"]: c for c in cells if c["variant"] == n} for n in names}
    table = {n: {m: summarise(v) for m in METRICS if (v := [c[m] for c in rows.values() if c.get(m) is not None])}
             for n, rows in by.items() if rows}
    paired = {}
    for ref in names:
        for n in names:
            seeds = sorted(set(by[n]) & set(by[ref]))
            if n != ref and len(seeds) >= 2:
                paired[f"{n}|{ref}"] = {m: summarise([by[n][s][m] - by[ref][s][m] for s in seeds])
                                        for m in ("test_accuracy", "test_macro_f1")}
    return {"name": cfg.name, "dataset": base.dataset, "base_version": base.id, "classes": base.classes, "config": cfg.model_dump(),
            "complete": len(cells) == len(names) * len(cfg.seeds), "cells": cells, "table": table, "paired": paired}


def markdown(r: dict[str, Any]) -> str:
    def f(s: dict | None, scale: float = 1, d: int = 2) -> str:
        if not s:
            return "–"
        return f"{s['mean'] * scale:.{d}f}" + (f" ± {s['std'] * scale:.{d}f}" if s["std"] is not None else "")

    t = r["table"]
    seeds = r["config"]["seeds"]
    lines = [f"# Benchmark {r['name']}", "", f"Dataset: {r['dataset']}, base version `{r['base_version']}`. Seeds: {seeds}. "
             f"Complete: {'yes' if r['complete'] else 'NO'}. Values are mean ± sample standard deviation.", "",
             "| Variant | Test accuracy % | Test macro-F1 % | Worst-class recall % | Train size | Wrong labels in set % "
             "| Duplicates % | Training CPU s | Selection CPU s |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n, m in t.items():
        lines.append(f"| {n} | {f(m['test_accuracy'], 100)} | {f(m['test_macro_f1'], 100)} | {f(m['worst_class_recall'], 100)} | "
                     f"{m['train_size']['mean']:.0f} | {f(m['noise_in_set'], 100, 1)} | {f(m['duplicate_rate'], 100, 1)} | "
                     f"{f(m['train_cpu_seconds'], 1, 0)} | {f(m['select_cpu_seconds'], 1, 1)} |")
    if "adea" in t:
        lines += ["", "## Paired differences: ADEA minus variant (macro-F1, percentage points)", "",
                  "| Compared with | Mean difference | 95% confidence interval |", "|---|---|---|"]
        for n in t:
            d = r["paired"].get(f"adea|{n}")
            if d:
                x = d["test_macro_f1"]
                lines.append(f"| {n} | {x['mean'] * 100:+.2f} | {x['ci_low'] * 100:+.2f} to {x['ci_high'] * 100:+.2f} |")
        if "noise_precision" in t["adea"]:
            lines += ["", f"ADEA label-noise detection: precision {f(t['adea']['noise_precision'], 100, 1)} %, "
                      f"recall {f(t['adea']['noise_recall'], 100, 1)} %."]
    return "\n".join(lines) + "\n"


def tune(store: VersionStore, base: Version, cfg: BenchmarkConfig, home: Path, trials: int, seed: int) -> dict[str, Any]:
    """Search ADEA's prior weights on validation macro-F1, using a seed kept out of the benchmark."""
    import optuna

    if seed in cfg.seeds:
        raise ValidationError("tune on a seed that the benchmark does not use")
    root = corrupt(store, base, cfg.corruption.model_copy(update={"seed": seed}))

    def objective(trial: optuna.Trial) -> float:
        d = cfg.evolution.model_dump()
        d["strategy"], d["seed"], d["train"]["seed"] = "adea", seed, seed
        d["adea"]["weights"] = {n: trial.suggest_float(n, 0.05, 2.0, log=True) for n in d["adea"]["weights"]}
        state = evolve(store, root, EvolutionConfig.model_validate(d), home)
        return max(r["val_macro_f1"] for r in state["rounds"] if r["version"] == state["head"])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed), load_if_exists=True,
                                study_name=f"{cfg.name}-{base.id}-{seed}", storage=f"sqlite:///{(home / 'optuna.db').resolve().as_posix()}")
    study.enqueue_trial(cfg.evolution.adea.weights.model_dump(), skip_if_exists=True)
    study.optimize(objective, n_trials=trials)
    return {"best_value": study.best_value, "best_weights": study.best_params, "trials": len(study.trials),
            "default_value": study.trials[0].value}
