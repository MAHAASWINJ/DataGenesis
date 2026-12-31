# DataGenesis

DataGenesis improves a *training dataset* using feedback from the model trained on it. It trains a model, measures what each available sample would add, builds a new immutable version of the dataset, retrains, and keeps the new version only if validation results hold up.

Its selection method, **ADEA** (Adaptive Dataset Evolution Algorithm), scores samples by uncertainty, diversity, class rarity and difficulty, and penalises redundancy and likely label errors. It adjusts the weights of these signals between rounds from measured evidence.

<!-- RESULTS -->
> **Status:** the multi-seed benchmarks are still running, so no results are claimed yet. The Benchmarks, Experiments and Limitations pages will be added when they finish.

## Quick start

Needs Python 3.12+ and Node.js 22+. No GPU and no download: the demonstration uses 1,797 real handwritten digits that ship with scikit-learn.

```bash
./scripts/setup.sh            # Windows: powershell -File scripts/setup.ps1
source .venv/bin/activate     # Windows: .venv\Scripts\activate
dg evolve digits --config configs/evolve-digits.yaml     # about a minute
dg serve                                                 # http://127.0.0.1:8000
```

API documentation is served at `/docs`.

## Common commands

| Command | What it does |
|---|---|
| `dg download fashion_mnist` | Download a public dataset and verify its checksum. Also `cifar10`, `cifar100`, `tiny_imagenet` |
| `dg import fashion_mnist` | Import, validate and split it |
| `dg import folder --path pets/ --name pets` | Import your own images, one folder per class |
| `dg train VERSION --config FILE --test` | Train on one dataset version |
| `dg evolve DATASET --config FILE` | Run or resume dataset evolution |
| `dg rollback DATASET VERSION` | Point a dataset at an earlier version |
| `dg benchmark configs/benchmark-digits.yaml` | Compare all strategies |
| `dg tune FILE --trials 20` | Tune ADEA's prior weights with Optuna, on a separate seed |
| `dg verify VERSION` | Re-hash a version's manifest and pixels |
| `dg export VERSION OUT --fmt parquet` | Export as Parquet or WebDataset shards |

Every long command can be interrupted and run again; it continues where it stopped.

## Repository

```
src/datagenesis/
  data/           sources, storage, versions, import, profiling, export, controlled corruption
  ml/             models, training, inference, metrics
  intelligence/   signals, nearest neighbours, ADEA, baselines, synthetic samples
  evolution/      the closed loop
  benchmark/      multi-seed comparisons, ablations, statistics, tuning
  db/  jobs.py  service.py  api/  cli.py
frontend/         React dashboard
configs/          example and benchmark configurations
tests/            test suite, runs without a GPU or a download
docs/
```

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Algorithm](docs/ALGORITHM_DESIGN.md) · [Research methodology](docs/RESEARCH_METHODOLOGY.md) · [Data pipeline](docs/DATA_PIPELINE.md) · [API](docs/API_DOCUMENTATION.md) · [Contributing](CONTRIBUTING.md)

## License

MIT for this code. Datasets keep their own licences; check them before use.
