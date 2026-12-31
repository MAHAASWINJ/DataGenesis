# API

Run `dg serve`. Interactive documentation is at `http://127.0.0.1:8000/docs`. There is **no authentication**: keep the server on localhost.

Requests that start work return `202` and a job number. Errors return `{"detail": "..."}` with 404 (not found), 409 (integrity failure) or 422 (invalid input).

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health`, `/api/overview` | Status and totals |
| GET | `/api/sources` | Public datasets and whether they are downloaded |
| GET | `/api/datasets` | Datasets |
| POST | `/api/datasets/import` | Import a public dataset |
| POST | `/api/datasets/upload` | Upload a zip (`file`, `name`, `image_size`, `grayscale`) |
| GET | `/api/datasets/{name}/versions` | Versions, with the head marked |
| POST | `/api/datasets/{name}/rollback` | Move the head |
| GET | `/api/versions/{id}`, `.../profile`, `.../samples` | Lineage, statistics, samples |
| GET | `/api/versions/{id}/images/{sample}` | One image as PNG |
| POST | `/api/versions/{id}/verify` | Check checksums |
| GET | `/api/compare?a=&b=` | Difference between two versions |
| GET, POST | `/api/experiments` | List or start training |
| GET | `/api/experiments/{id}` | Curves, metrics, confusion matrix |
| GET, POST | `/api/evolutions` | List or start evolution |
| GET | `/api/evolutions/{id}` | One run with its rounds |
| GET | `/api/evolutions/{id}/rounds/{n}/analysis` | Signal histograms and clusters |
| GET | `/api/evolutions/{id}/rounds/{n}/samples` | Samples by outcome |
| GET, POST | `/api/benchmarks` | List or start a benchmark |
| GET | `/api/benchmarks/{name}`, `.../report` | Results as JSON or Markdown |
| GET | `/api/jobs`, `/api/jobs/{id}` | Jobs and progress |
| POST | `/api/jobs/{id}/cancel` | Cancel; a running job stops at its next progress report |

```bash
curl -X POST localhost:8000/api/evolutions -H "Content-Type: application/json" -d '{
  "dataset": "digits",
  "config": {"strategy": "adea", "initial_size": 200, "add_per_round": 100, "rounds": 3,
             "train": {"width": 8, "steps": 60, "batch_size": 32, "eval_every": 20, "flip": false}}}'
# {"job": 1}
curl localhost:8000/api/jobs/1
curl localhost:8000/api/evolutions
```
