"""Engine / session management (SQLite through SQLAlchemy)."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from src.config import DATABASE_URL
from src.db.models import Base


class Database:
    def __init__(self, url: str = DATABASE_URL):
        parsed = make_url(url)
        if parsed.get_backend_name() == "sqlite" and parsed.database not in (None, "", ":memory:"):
            Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
        connect_args = {"check_same_thread": False} if parsed.get_backend_name() == "sqlite" else {}
        self.engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)
        if parsed.get_backend_name() == "sqlite":
            @event.listens_for(self.engine, "connect")
            def _fk_on(dbapi_conn, _record):          # enforce ON DELETE CASCADE etc.
                dbapi_conn.execute("PRAGMA foreign_keys=ON")

    def create_all(self) -> None:
        Base.metadata.create_all(self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Commit on success, roll back on any error, always close."""
        session = Session(self.engine, expire_on_commit=False)
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


@lru_cache(maxsize=1)
def get_database() -> Database:
    """Process-wide database (created and migrated on first use)."""
    db = Database()
    db.create_all()
    return db
