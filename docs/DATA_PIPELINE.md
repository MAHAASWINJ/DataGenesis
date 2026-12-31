# Data pipeline

```mermaid
flowchart TD
  A[Source, read one image at a time] --> B{Valid?}
  B -->|unreadable, blank, bad label| Q[Issue list]
  B -->|yes| C[Hash and write to shards]
  C --> D[Assign splits, grouped by image hash]
  D --> E[Remove copies shared between splits]
  E --> F[Root version]
  F --> G[Profile] & H[Evolution] & X[Export]
```

## Sources

| Source | How |
|---|---|
| `digits` | Bundled with scikit-learn |
| `fashion_mnist`, `cifar10`, `cifar100`, `tiny_imagenet` | `dg download NAME`, then `dg import NAME`. Checksums are verified |
| `folder` | `class/image.png`, or `train|val|test/class/image.png` |
| Zip upload | From the dashboard. Unsafe paths and oversized archives are refused |
| `huggingface` | `dg import huggingface --name OWNER/DATASET`, streamed. Needs the `interchange` extra |

Tiny ImageNet's test labels are not public, so its official validation set serves as the test set.

## Checks at import

| Issue | Action |
|---|---|
| `corrupted`, `unsupported`, `blank`, `bad_label` | Left out and recorded |
| `label_conflict`: identical images with different labels | Kept and recorded; the noise signal should catch them |
| `cross_split_duplicate` | The copy in the less protected split is removed (test > validation > probe > train) |

Official splits are respected. Missing ones are cut from training data, stratified by class.

## Storage

```
workspace/
  raw/            downloads
  assets/ID/      shard-00000.npy ..., asset.json (checksums)
  versions/ID/    manifest.parquet, version.json (read-only)
  runs/ID/        best.pt, result.json, test.json
  evolutions/ID/  state.json, round-001/signals.parquet ...
  benchmarks/     one JSON file per cell, report.json, report.md, cells.csv
```

A manifest row holds: `sample_id, asset, row, label, split, sha, origin, parent_id, op`. `origin` is `original`, `duplicate` (added by controlled damage) or `synthetic`.

## Scale

Import, training, inference and export stream. Embeddings, signals and manifests of the training pool are held in memory: about 0.5 KB per sample for a 128-value embedding, so roughly 0.5 GB for a million samples. Neighbour search switches from exact to HNSW above 20,000 samples. The largest pool actually run is given in [BENCHMARKS.md](BENCHMARKS.md); larger ones are untested.

`dvc.yaml` describes the import and benchmark steps for people who use DVC. DataGenesis has its own versioning and does not need it.
