import json
import shutil

import numpy as np
import polars as pl
import pytest
import torch

from datagenesis import jobs, service
from datagenesis.benchmark import runner
from datagenesis.config import BenchmarkConfig, CorruptionConfig, EvolutionConfig, TrainConfig
from datagenesis.errors import ValidationError
from datagenesis.evolution import engine as evo
from datagenesis.ml import engine as ml
from datagenesis.ml.models import build


@pytest.fixture(scope="module", autouse=True)
def database(root):
    from datagenesis.db.session import migrate
    migrate()
    service.import_dataset("digits")


@pytest.mark.parametrize("arch", ["resnet18", "efficientnet_b0", "vit_tiny"])
def test_architectures(arch):
    logits, emb = build(TrainConfig(arch=arch, width=4), [28, 28, 1], 7).eval()(torch.zeros(2, 1, 28, 28))
    assert logits.shape == (2, 7) and emb.ndim == 2


def test_full_width_resnet18_has_the_standard_size():
    n = sum(p.numel() for p in build(TrainConfig(), [32, 32, 3], 10).parameters())
    assert n == 11_173_962          # the usual CIFAR ResNet-18


@pytest.mark.parametrize("channels", [1, 3])
def test_gradients_are_reproducible(channels):
    """Guards against a oneDNN fault that channels_last inputs trigger (see to_tensor)."""
    x = np.random.default_rng(0).integers(0, 256, (16, 16, 16, channels), np.uint8)

    def grads():
        ml.seed_everything(0)
        m = build(TrainConfig(width=4), [16, 16, channels], 10)
        t = ml.to_tensor(x, [0.5] * channels, [0.5] * channels, torch.device("cpu"))
        torch.nn.functional.cross_entropy(m(t)[0], torch.arange(16) % 10).backward()
        return torch.cat([p.grad.flatten() for p in m.parameters()])

    first = grads()
    assert all(torch.equal(first, grads()) for _ in range(4))


def test_interrupted_training_resumes_exactly(store, root, tiny_train, tmp_path):
    whole = ml.train(store, root, tiny_train, tmp_path / "a")
    with pytest.raises(KeyboardInterrupt):
        ml.train(store, root, tiny_train, tmp_path / "b", stop_at=8)
    resumed = ml.train(store, root, tiny_train, tmp_path / "b")
    assert not resumed.cached and resumed.result["history"] == whole.result["history"]
    a, b = (torch.load(r.dir / "best.pt", weights_only=True) for r in (whole, resumed))
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert ml.train(store, root, tiny_train, tmp_path / "b").cached


def test_training_learns(store, root, tmp_path):
    r = ml.train(store, root, TrainConfig(width=8, steps=60, batch_size=32, eval_every=30, flip=False, crop_pad=1), tmp_path)
    assert r.result["val"]["accuracy"] > 0.8
    assert ml.test_metrics(store, root, r)["accuracy"] > 0.8


def test_early_stopping(store, root, tmp_path):
    cfg = TrainConfig(width=4, steps=40, batch_size=8, lr=1e-9, eval_every=1, early_stop_patience=3)
    r = ml.train(store, root, cfg, tmp_path).result
    assert r["early_stopped"] and r["steps_done"] < 40


def test_embeddings(store, root, tiny_train, tmp_path):
    t = ml.train(store, root, tiny_train, tmp_path)
    p, e = ml.predict(ml.load_model(t, root.shape), store, store.split(root.id, "val"), t.result["mean"], t.result["std"], True)
    assert p.sum(1) == pytest.approx(1, abs=1e-4) and e.shape == (root.counts["val"], 32) and np.isfinite(e).all()


# -- evolution -------------------------------------------------------------------------------------------------------
def test_adea_evolution_end_to_end(store, damaged, tiny_evolution, tmp_path):
    s = evo.evolve(store, damaged, tiny_evolution, tmp_path)
    assert s["status"] == "finished" and [r["round"] for r in s["rounds"]] == [0, 1, 2]
    head = store.split(s["head"], "train")
    assert head.height == 180 and 0 < s["final"]["synthetic"] <= 18
    pool = set(store.split(damaged.id, "train")["sample_id"])
    assert set(head.filter(pl.col("origin") != "synthetic")["sample_id"]) <= pool
    assert len(store.lineage(s["head"])) == 4
    assert "weight_reward" in s["rounds"][2]
    sig = pl.read_parquet(tmp_path / "evolutions" / s["run"] / "round-002" / "signals.parquet")
    assert sig.height == 600 and sig.filter(pl.col("reason") == "selected").height == s["rounds"][2]["added"]


def test_interrupted_evolution_gives_the_same_result(store, damaged, tiny_evolution, tmp_path):
    class Stop(Exception):
        pass

    def crash(kind, d):
        if kind == "round" and d["round"] == 1:
            raise Stop

    whole = evo.evolve(store, damaged, tiny_evolution, tmp_path / "a")
    with pytest.raises(Stop):
        evo.evolve(store, damaged, tiny_evolution, tmp_path / "b", crash)
    again = evo.evolve(store, damaged, tiny_evolution, tmp_path / "b")
    assert again["head"] == whole["head"] and again["test"] == whole["test"]


def test_worse_round_is_rolled_back(store, damaged, tiny_evolution, tmp_path, monkeypatch):
    real, seen = ml.train, []

    def fake(store_, version, *a, **k):
        t = real(store_, version, *a, **k)
        if version.id not in seen:
            seen.append(version.id)
        score = [0.5, 0.4, 0.6][seen.index(version.id)]          # round 1 is worse, round 2 is better
        return ml.Trained(t.dir, {**t.result, "val": {**t.result["val"], "macro_f1": score}}, t.cached)

    monkeypatch.setattr(ml, "train", fake)
    s = evo.evolve(store, damaged, tiny_evolution.model_copy(update={"rollback": True}), tmp_path)
    assert [r["accepted"] for r in s["rounds"]] == [True, False, True]
    start, rejected, last = (r["version"] for r in s["rounds"])
    assert s["head"] == last and store.get(last).parent == start
    assert s["rounds"][2]["requested"] == 20                      # half the step after a rollback
    assert store.get(rejected).id == rejected                     # the rejected version is kept


def test_evaluation_data_never_reaches_the_selector(store, damaged, tiny_evolution, tmp_path, monkeypatch):
    asked = []
    real = store.split
    monkeypatch.setattr(store, "split", lambda v, s: asked.append(s) or real(v, s))
    pool = evo.Pool(store, damaged)
    assert asked == ["train", "probe"]
    held = pl.concat([real(damaged.id, "val"), real(damaged.id, "test")])
    assert not set(pool.frame["sha"]) & set(held["sha"]) and not set(pool.probe["sha"]) & set(held["sha"])


@pytest.mark.parametrize("strategy", ["class_balanced", "uncertainty", "diversity", "clean_balanced"])
def test_baseline_strategies_run(store, damaged, tiny_evolution, tmp_path, strategy):
    s = evo.evolve(store, damaged, tiny_evolution.model_copy(update={"strategy": strategy, "rounds": 1}), tmp_path)
    assert s["final"]["train_size"] == 140 and s["final"]["synthetic"] == 0
    if strategy == "clean_balanced":
        sig = pl.read_parquet(tmp_path / "evolutions" / s["run"] / "round-001" / "signals.parquet")
        assert sig.filter(pl.col("reason") == "selected")["noise"].max() < 0.7


@pytest.mark.parametrize("change", [{"max_train_size": 120}, {"time_budget_s": 1e-6}])
def test_budgets_stop_evolution(store, damaged, tiny_evolution, tmp_path, change):
    s = evo.evolve(store, damaged, tiny_evolution.model_copy(update=change), tmp_path)
    assert "budget" in s["stop_reason"]
    assert s["final"]["train_size"] <= 120


# -- service, jobs and benchmark -----------------------------------------------------------------------------------------
def test_database_follows_the_run_and_rollback(tiny_evolution):
    s = service.evolve_dataset("digits", tiny_evolution)
    assert service.get_dataset("digits").head_version == s["head"]
    first = s["rounds"][0]["version"]
    service.set_head("digits", first)
    assert service.get_dataset("digits").head_version == first
    assert service.store().get(s["head"])                            # rolling back deletes nothing


def test_rollback_rejects_foreign_versions(damaged):
    with pytest.raises(ValidationError):
        service.set_head("digits", damaged.id)


def test_job_lifecycle_and_recovery(root, tiny_train):
    from datetime import timedelta

    from datagenesis.db.models import Job, now
    from datagenesis.db.session import session

    ok = jobs.submit("train", {"version": root.id, "config": tiny_train.model_dump()})
    bad = jobs.submit("train", {"version": "missing", "config": {}})
    # A worker that claimed the job and died
    job = jobs.claim()
    assert job.id == ok
    with session() as s:
        s.get(Job, ok).heartbeat = now() - timedelta(minutes=5)
    assert jobs.recover() == 1
    while jobs.run_one():
        pass
    with session() as s:
        a, b = s.get(Job, ok), s.get(Job, bad)
        assert (a.status, a.attempts) == ("finished", 2)
        assert b.status == "failed" and "not found" in b.error


def test_benchmark_is_fair_and_resumable(store, root, tiny_evolution, tmp_path):
    cfg = BenchmarkConfig(name="t", dataset="digits", seeds=[0, 1], strategies=["full", "random", "adea"], ablations=["no_noise"],
                          corruption=CorruptionConfig(pool_size=400, label_noise=0.1, duplicate_fraction=0.1),
                          evolution=tiny_evolution.model_copy(update={"rounds": 1, "augment": {"enabled": False}}))
    r = runner.run(store, root, cfg, tmp_path)
    assert r["complete"] and len(r["cells"]) == 8
    for seed in (0, 1):
        cells = {c["variant"]: c for c in r["cells"] if c["seed"] == seed}
        assert len({c["root"] for c in cells.values()}) == 1
        assert cells["random"]["val_curve"][0] == cells["adea"]["val_curve"][0]       # same starting model
        assert cells["random"]["train_size"] == cells["adea"]["train_size"] == cells["adea_no_noise"]["train_size"] == 140
        assert cells["full"]["train_size"] == 400
    out = next((tmp_path / "benchmarks").iterdir())
    (out / "adea-s1.json").unlink()
    again = runner.run(store, root, cfg, tmp_path)
    assert json.dumps(again["table"]["adea"]["test_macro_f1"]) == json.dumps(r["table"]["adea"]["test_macro_f1"])
    assert "| adea |" in (out / "report.md").read_text()


def test_summary_statistics():
    s = runner.summarise([1.0, 2.0, 3.0])
    assert s["mean"] == 2 and s["std"] == 1
    assert s["ci_high"] == pytest.approx(2 + 4.3027 / 3**0.5, abs=1e-3)
    assert runner.summarise([1.0])["ci_low"] is None


def test_unknown_config_keys_are_rejected():
    with pytest.raises(ValueError):
        EvolutionConfig.model_validate({"strategi": "adea"})
    with pytest.raises(ValueError):
        BenchmarkConfig(name="x", dataset="d", ablations=["no_such"])


def test_disk_has_no_partial_directories(home):
    assert not list(home.rglob(".tmp-*")) and shutil.disk_usage(home).free > 0
