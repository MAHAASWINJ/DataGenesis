"""The closed loop: train, analyse, select, build a version, retrain, then accept or roll back.

Progress is saved after every round, and training resumes from its own checkpoints, so calling ``evolve``
again with the same configuration continues an interrupted run. The validation split decides only acceptance
and checkpoint choice. The test split is scored once, for the final version.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..config import EvolutionConfig
from ..data.versions import Version, VersionStore
from ..errors import ValidationError
from ..intelligence import adea, augment, strategies
from ..intelligence.signals import compute, gradient_alignment
from ..logs import get
from ..ml import engine as ml
from ..util import digest, read_json, write_json

log = get(__name__)
Hook = Callable[[str, dict[str, Any]], None]


def run_id(root: str, cfg: EvolutionConfig) -> str:
    return digest([ml.ENGINE_VERSION, root, cfg.model_dump()], 16)


class Pool:
    """The root's training split: the only rows any strategy may choose from."""

    def __init__(self, store: VersionStore, root: Version) -> None:
        self.frame = store.split(root.id, "train")
        self.probe = store.split(root.id, "probe")
        self.y = self.frame["label"].to_numpy()
        self.ids = self.frame["sample_id"]
        self.n = self.frame.height

    def members(self, train: pl.DataFrame) -> np.ndarray:
        return self.ids.is_in(train["sample_id"].to_list()).to_numpy()


def evolve(store: VersionStore, root: Version, cfg: EvolutionConfig, home: Path, hook: Hook | None = None) -> dict[str, Any]:
    if root.kind != "root":
        raise ValidationError("evolution starts from a root version")
    emit: Hook = hook or (lambda kind, data: None)
    rid = run_id(root.id, cfg)
    out = home / "evolutions" / rid
    state_file = out / "state.json"
    if state_file.is_file():
        state = read_json(state_file)
        if state["status"] == "finished":
            return state
        log.info("resuming evolution", run=rid, next_round=len(state["rounds"]))
    else:
        state = {"run": rid, "root": root.id, "config": cfg.model_dump(), "status": "running", "head": None,
                 "weights": adea.prior(cfg.adea).tolist(), "k": cfg.add_per_round, "rounds": [], "elapsed": 0.0}
    pool = Pool(store, root)
    runs = home / "runs"
    began, before = time.perf_counter(), state["elapsed"]

    def save() -> None:
        state["elapsed"] = before + time.perf_counter() - began
        write_json(state_file, state)
        emit("state", state)

    def fit(v: Version) -> ml.Trained:
        emit("version", v.__dict__)
        t = ml.train(store, v, cfg.train, runs, lambda p: emit("progress", {"version": v.id, **p}))
        emit("trained", t.result)
        return t

    # Round 0: the shared starting point. Every strategy with the same seed starts from the same samples.
    if not state["rounds"]:
        if cfg.strategy == "full":
            head = root
        else:
            if cfg.initial_size >= pool.n:
                raise ValidationError(f"initial_size must be below the pool size ({pool.n})")
            first = np.random.default_rng([cfg.seed, 1]).permutation(pool.n)[: cfg.initial_size]
            head = store.create_child(root, pool.frame[np.sort(first)], "initial", {"size": cfg.initial_size, "seed": cfg.seed})
        trained = fit(head)
        state["head"] = head.id
        state["rounds"].append(_record(0, None, head, trained, True, {}))
        save()

    stop = "strategy has no rounds" if cfg.strategy == "full" else ""
    while not stop:
        n = len(state["rounds"])
        stop = _stop_reason(state, cfg, pool, store, before + time.perf_counter() - began)
        if stop:
            break
        head = store.get(state["head"])
        trained = fit(head)
        t0, c0 = time.perf_counter(), time.process_time()
        cand, info = _next_version(store, pool, head, trained, state, cfg, out, n)
        info["select_seconds"] = round(time.perf_counter() - t0, 3)
        info["select_cpu_seconds"] = round(time.process_time() - c0, 3)
        if cand is None:
            stop = "no eligible samples remain"
            break
        new = fit(cand)
        old_f1, new_f1 = trained.result["val"]["macro_f1"], new.result["val"]["macro_f1"]
        accepted = not cfg.rollback or new_f1 >= old_f1 - cfg.tolerance
        state["rounds"].append(_record(n, head, cand, new, accepted, info))
        if accepted:
            state["head"] = cand.id
        else:
            state["k"] = max(1, state["k"] // 2)
            log.info("rolled back", run=rid, round=n, val_before=round(old_f1, 4), val_after=round(new_f1, 4))
        emit("round", {"run": rid, **state["rounds"][-1]})
        save()

    head = store.get(state["head"])
    final = fit(head)
    state["test"] = ml.test_metrics(store, head, final)
    state["final"] = _final_stats(state, store, head)
    state["stop_reason"], state["status"] = stop, "finished"
    save()
    return state


def _record(n: int, base: Version | None, cand: Version, t: ml.Trained, accepted: bool, info: dict) -> dict[str, Any]:
    r = t.result
    return {"round": n, "base": base.id if base else None, "version": cand.id, "experiment": r["run"], "accepted": accepted,
            "train_size": r["train_size"], "val_accuracy": r["val"]["accuracy"], "val_macro_f1": r["val"]["macro_f1"],
            "train_seconds": r["resources"]["seconds"], "train_cpu_seconds": r["resources"]["cpu_seconds"],
            "cpu_percent": r["resources"]["cpu_percent"],
            "peak_rss_mb": r["resources"]["peak_rss_mb"], **info}


def _stop_reason(state: dict, cfg: EvolutionConfig, pool: Pool, store: VersionStore, elapsed: float) -> str:
    rounds = state["rounds"]
    size = store.get(state["head"]).counts["train"]
    if len(rounds) > cfg.rounds:
        return "round limit reached"
    if cfg.max_train_size and size >= cfg.max_train_size:
        return "dataset size budget reached"
    if cfg.time_budget_s and elapsed >= cfg.time_budget_s:
        return "time budget reached"
    if size >= pool.n:
        return "pool exhausted"
    if cfg.patience and len(rounds) > cfg.patience:
        scores = [r["val_macro_f1"] for r in rounds]
        if max(scores[-cfg.patience:]) <= max(scores[: -cfg.patience]):
            return "no improvement"
    return ""


def _next_version(store: VersionStore, pool: Pool, head: Version, trained: ml.Trained, state: dict,
                  cfg: EvolutionConfig, out: Path, n: int) -> tuple[Version | None, dict[str, Any]]:
    train = store.split(head.id, "train")
    member = pool.members(train)
    free = np.flatnonzero(~member)
    rng = np.random.default_rng([cfg.seed, 2, n])
    k = state["k"]
    if cfg.max_train_size:
        k = min(k, cfg.max_train_size - train.height)
    info: dict[str, Any] = {"requested": k}
    if not len(free) or k <= 0:
        return None, info

    if cfg.strategy == "random":
        chosen, pruned, extra = strategies.random_choice(free, k, rng), np.empty(0, int), None
    elif cfg.strategy == "class_balanced":
        chosen, pruned, extra = strategies.class_balanced(free, pool.y, member, k, rng), np.empty(0, int), None
    else:
        chosen, pruned, extra = _model_based(store, pool, head, trained, state, cfg, out, n, train, member, k, info)
    if not len(chosen) and extra is None:
        return None, info

    keep = member.copy()
    keep[pruned] = False
    keep[chosen] = True
    parts = [pool.frame.filter(pl.Series(keep)), train.filter(pl.col("origin") == "synthetic")]
    if extra is not None:
        parts.append(extra)
    new = pl.concat(parts)
    info |= {"added": len(chosen), "pruned": len(pruned), "synthetic": extra.height if extra is not None else 0}
    version = store.create_child(head, new, f"evolved:{cfg.strategy}", {"round": n, "seed": cfg.seed, **info})
    return version, info


def _model_based(store: VersionStore, pool: Pool, head: Version, trained: ml.Trained, state: dict, cfg: EvolutionConfig,
                 out: Path, n: int, train: pl.DataFrame, member: np.ndarray, k: int, info: dict):
    r = trained.result
    model = ml.load_model(trained, head.shape)
    p, emb = ml.predict(model, store, pool.frame, r["mean"], r["std"], embeddings=True)
    assert emb is not None
    s = compute(p, emb, pool.y, member, cfg.adea, cfg.seed)
    none = np.empty(0, int)
    folder = out / f"round-{n:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    if cfg.strategy != "adea":
        free = np.flatnonzero(~member)
        if cfg.strategy == "uncertainty":
            chosen = strategies.uncertainty_only(free, s, k)
        elif cfg.strategy == "diversity":
            chosen = strategies.k_center(free, s, member, k)
        else:       # clean_balanced: ADEA's noise filter followed by plain class-balanced sampling
            clean = free[s.noise[free] < cfg.adea.noise_threshold]
            chosen = strategies.class_balanced(clean, pool.y, member, k, np.random.default_rng([cfg.seed, 2, n]))
        reasons = np.where(member, "already in dataset", "not selected").astype(object)
        reasons[chosen] = "selected"
        _save_signals(folder, pool, s, reasons)
        return chosen, none, None

    # -- What earlier rounds taught us --------------------------------------------------------------------
    last = state["rounds"][-1]
    weights = np.array(state["weights"])
    difficulty = s.difficulty
    penalty = np.zeros(pool.n)
    if n > 1:
        previous = pl.read_parquet(out / f"round-{n - 1:03d}" / "signals.parquet")
        # An average over rounds separates persistently hard samples from one-off mistakes.
        b = cfg.adea.difficulty_ema
        difficulty = b * s.difficulty + (1 - b) * previous["difficulty"].to_numpy()
        for old in range(1, n):
            if not state["rounds"][old]["accepted"]:
                f = pl.read_parquet(out / f"round-{old:03d}" / "signals.parquet", columns=["reason"])
                penalty[(f["reason"] == "selected").to_numpy()] = cfg.adea.cooldown
        if cfg.adea.adapt and last["accepted"] and pool.probe.height:
            probe_p, probe_emb = ml.predict(model, store, pool.probe, r["mean"], r["std"], embeddings=True)
            assert probe_emb is not None
            gain = gradient_alignment(p, emb, pool.y, probe_p, probe_emb, pool.probe["label"].to_numpy())
            unused = ~member & np.isfinite(previous["utility"].to_numpy())
            comps = previous.select(adea.NAMES).to_numpy()
            weights, reward = adea.adapt(weights, comps[unused], gain[unused], cfg.adea)
            info["weight_reward"] = dict(zip(adea.NAMES, reward.round(4).tolist(), strict=True))
    info["weights"] = dict(zip(adea.NAMES, weights.round(4).tolist(), strict=True))
    state["weights"] = weights.tolist()

    budget = int(k * cfg.augment.max_fraction) if cfg.augment.enabled else 0
    if budget:
        # The synthetic share holds over the whole version, not just over this round.
        have = train.filter(pl.col("origin") == "synthetic").height
        budget = max(0, min(budget, int((train.height + k) * cfg.augment.max_fraction) - have))
    sel = adea.select(s, pool.y, member, k - budget, weights, cfg.adea, difficulty, penalty)
    comp = sel.components
    _save_signals(folder, pool, s, sel.reasons, comp, sel.utility)
    info["flagged_noise"] = int((s.noise >= cfg.adea.noise_threshold).sum())
    extra = None
    if budget:
        keep = member.copy()
        keep[sel.pruned] = False
        keep[sel.chosen] = True
        syn = augment.generate(store, pool.frame.filter(pl.Series(keep)), s.noise[keep], model, r["mean"], r["std"],
                               len(head.classes), budget, cfg.augment, cfg.seed * 1000 + n)
        info |= {"synthetic_attempted": syn.attempted, "synthetic_rejected": syn.rejected}
        extra = syn.frame if syn.frame.height else None
        short = budget - syn.frame.height
        if short:       # unused synthetic budget goes to the next-best real samples
            u = np.where(np.isfinite(sel.utility) & ~keep & (s.noise < cfg.adea.noise_threshold), sel.utility, -np.inf)
            more = np.argsort(-u, kind="stable")[:short]
            more = more[np.isfinite(u[more])]
            sel.chosen = np.concatenate([sel.chosen, more])
            sel.reasons[more] = "selected"
            _save_signals(folder, pool, s, sel.reasons, comp, sel.utility)
    return sel.chosen, sel.pruned, extra


def _save_signals(folder: Path, pool: Pool, s, reasons: np.ndarray, comp: np.ndarray | None = None,
                  utility: np.ndarray | None = None) -> None:
    data: dict[str, Any] = {"sample_id": pool.ids, "label": pool.y, "pred": s.pred, "p_label": s.p_label}
    if comp is None:
        data |= {"uncertainty": s.uncertainty, "difficulty": s.difficulty, "noise": s.noise, "redundancy": s.nn_similarity.clip(0, 1)}
    else:
        data |= {name: comp[:, j] for j, name in enumerate(adea.NAMES)} | {"utility": utility}
    data |= {"cluster": s.cluster, "nn_similarity": s.nn_similarity, "reason": reasons.astype(str)}
    pl.DataFrame(data).write_parquet(folder / "signals.parquet")


def _final_stats(state: dict, store: VersionStore, head: Version) -> dict[str, Any]:
    train = store.split(head.id, "train")
    rounds = state["rounds"]
    return {
        "train_size": train.height,
        "duplicate_rate": 1 - train["sha"].n_unique() / train.height,
        "synthetic": train.filter(pl.col("origin") == "synthetic").height,
        "train_seconds": round(sum(r["train_seconds"] for r in rounds), 3),
        "select_seconds": round(sum(r.get("select_seconds", 0) for r in rounds), 3),
        "train_cpu_seconds": round(sum(r["train_cpu_seconds"] for r in rounds), 3),
        "select_cpu_seconds": round(sum(r.get("select_cpu_seconds", 0) for r in rounds), 3),
        "class_counts": [dict(train.group_by("label").len().iter_rows()).get(i, 0) for i in range(len(head.classes))],
        "rollbacks": sum(not r["accepted"] for r in rounds),
    }
