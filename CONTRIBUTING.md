# Contributing

```bash
./scripts/setup.sh          # or scripts/setup.ps1
ruff check src tests && mypy && pytest
cd frontend && npm run build
```

- Change the database models only together with a migration: `alembic revision --autogenerate` against `src/datagenesis/db/migrations`.
- If a change alters training results, raise `ENGINE_VERSION` in `ml/engine.py`; otherwise old cached results are reused.
- A new strategy belongs in `intelligence/strategies.py` and in the `Strategy` type in `config.py`. It may read only what `Pool` provides.
- Never read validation or test data in selection code. `test_evaluation_data_never_reaches_the_selector` guards this.
- Report benchmark numbers only from finished runs, with the configuration file and seeds.
- To run the tests on PostgreSQL, set `DG_TEST_DATABASE_URL`.
