# Architecture

One Python package, one worker process, one web server and one database. There is no message broker and no cluster: the work is a sequence of long, CPU- or GPU-bound steps on one machine, so a database-backed queue is enough.

```mermaid
flowchart LR
  S[Sources: public sets, folders, zip] --> I[Import and validation]
  I --> V[(Immutable versions<br/>Parquet manifests + pixel shards)]
  V --> T[Training]
  T --> A[Signals]
  A --> E[ADEA selection]
  E -->|new version| V
  T -->|validation score| G{Accept?}
  G -->|yes| H[New head]
  G -->|no| R[Roll back]
  UI[Dashboard] --> API[FastAPI]
  API --> DB[(SQLite or PostgreSQL)]
  API -->|queues jobs| DB
  DB --> W[Worker] --> T
```

## Decisions

| Decision | Reason |
|---|---|
| Pixels in write-once `.npy` shards, read by memory map | Random access during training without loading a dataset into RAM |
| Versions are manifests that point to pixels | Many versions share the same bytes, so an evolved version costs kilobytes |
| Version id = hash of content and parent | The same input gives the same version; a changed file is detected |
| Training results cached by a hash of rows and configuration | Strategies with a common starting set train it once; interrupted work resumes |
| Per-sample signals in Parquet, metadata in the database | Signal tables have one row per sample per round, and are read as columns |
| Batches are a function of (seed, step) | A resumed run sees the same data as an uninterrupted one |
| Worker is a separate process | A crash in training cannot take the API down |

## Failure handling

- Files are written under a temporary name, then renamed.
- Training saves model, optimiser and step at evaluation points. Evolution saves its state after each round, and a benchmark saves each finished cell.
- The worker writes a heartbeat every 5 seconds. A job without one for 60 seconds is queued again, up to 3 attempts.
- MLflow is optional. If it fails, the training result is still kept.

## Database schema

```mermaid
erDiagram
  datasets { int id PK
    string name UK
    string root_version
    string head_version }
  dataset_versions { string id PK
    string parent FK
    string root
    string kind
    int train_size
    json counts
    string checksum }
  experiments { string id PK
    string version FK
    string status
    float val_macro_f1
    json history
    json result
    json test }
  evolution_runs { string id PK
    string root FK
    string strategy
    string status
    string head
    json config }
  evolution_rounds { int id PK
    string run FK
    int round
    string version FK
    string experiment FK
    bool accepted }
  benchmarks { int id PK
    string name UK
    bool complete
    json report }
  jobs { int id PK
    string kind
    string status
    json payload
    int attempts
    datetime heartbeat }
  dataset_versions ||--o{ dataset_versions : parent
  dataset_versions ||--o{ experiments : trains
  dataset_versions ||--o{ evolution_runs : root
  evolution_runs ||--|{ evolution_rounds : has
  experiments ||--o{ evolution_rounds : scores
```

Alembic migrations live in `src/datagenesis/db/migrations`. SQLite is the default. For PostgreSQL set `DG_DATABASE_URL`.
