from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session

from ..config import settings


@lru_cache
def engine() -> Engine:
    url = settings().db_url
    e = create_engine(url, pool_pre_ping=True, connect_args={"timeout": 30} if url.startswith("sqlite") else {})
    if url.startswith("sqlite"):
        @event.listens_for(e, "connect")
        def _pragmas(con, _record) -> None:
            con.execute("PRAGMA journal_mode=WAL")       # the API reads while the worker writes
            con.execute("PRAGMA foreign_keys=ON")
    return e


@contextmanager
def session() -> Iterator[Session]:
    with Session(engine(), expire_on_commit=False) as s, s.begin():
        yield s


def migrate() -> None:
    """Apply Alembic migrations up to the newest revision."""
    from alembic import command
    from alembic.config import Config

    cfg = Config()
    cfg.set_main_option("script_location", str(Path(__file__).parent / "migrations"))
    command.upgrade(cfg, "head")
