"""Atomic locked-split exposure accounting and allowlist-by-schema response projection."""

import datetime
import sqlite3
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from weightforge.config import get_settings
from weightforge.core.errors import BudgetExceeded
from weightforge.core.singletons import singleton
from weightforge.orchestrator.db_models import (
    init_db,
)

ModelT = TypeVar("ModelT", bound=BaseModel)


class BenchmarkLeakageGuard:
    """Enforces atomic exposure caps on locked splits and schema-only agent output projection."""

    def __init__(self):
        self._initialized = False

    def _sqlite_path(self) -> Path:
        settings = get_settings()
        settings.ensure_dirs()
        url = settings.resolved_database_url()
        for prefix in ("sqlite+aiosqlite:///", "sqlite:///"):
            if url.startswith(prefix):
                return Path(url.removeprefix(prefix))
        return settings.data_dir / "weightforge.db"

    def increment_exposure_sync(self, model_id: str, benchmark_suite: str, split: str = "test") -> tuple[int, int]:
        cap = get_settings().max_test_exposures
        db_path = self._sqlite_path()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        now = datetime.datetime.now(datetime.UTC).isoformat()
        conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout = 30000")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_exposures (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_id VARCHAR(128) NOT NULL,
                    benchmark_suite VARCHAR(128) NOT NULL,
                    split VARCHAR(32) NOT NULL,
                    exposure_count INTEGER DEFAULT 1,
                    last_accessed DATETIME,
                    CONSTRAINT uq_benchmark_exposure_scope UNIQUE (model_id, benchmark_suite, split)
                )
                """
            )
            conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO benchmark_exposures (model_id, benchmark_suite, split, exposure_count, last_accessed)
                    VALUES (?, ?, ?, 1, ?)
                    ON CONFLICT(model_id, benchmark_suite, split) DO UPDATE SET
                        exposure_count = benchmark_exposures.exposure_count + 1,
                        last_accessed = excluded.last_accessed
                    WHERE benchmark_exposures.exposure_count < ?
                    RETURNING exposure_count
                    """,
                    (model_id, benchmark_suite, split, now, cap),
                )
                row = cursor.fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    raise BudgetExceeded(f"Locked split '{split}' exposure cap ({cap}) reached for {benchmark_suite}")
                conn.execute("COMMIT")
                return int(row[0]), cap
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    def get_exposure_sync(self, model_id: str, benchmark_suite: str, split: str = "test") -> int:
        db_path = self._sqlite_path()
        if not db_path.exists():
            return 0
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_exposures (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_id VARCHAR(128) NOT NULL,
                    benchmark_suite VARCHAR(128) NOT NULL,
                    split VARCHAR(32) NOT NULL,
                    exposure_count INTEGER DEFAULT 1,
                    last_accessed DATETIME,
                    CONSTRAINT uq_benchmark_exposure_scope UNIQUE (model_id, benchmark_suite, split)
                )
                """
            )
            row = conn.execute(
                "SELECT exposure_count FROM benchmark_exposures WHERE model_id = ? AND benchmark_suite = ? AND split = ?",
                (model_id, benchmark_suite, split),
            ).fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()

    async def ensure_db(self) -> None:
        if not self._initialized:
            await init_db()
            self._initialized = True

    async def track_and_increment_exposure(self, model_id: str, benchmark_suite: str, split: str) -> int:
        count, _ = self.increment_exposure_sync(model_id, benchmark_suite, split)
        return count

    @staticmethod
    def project_response(model: ModelT) -> dict[str, object]:
        """Allowlist-by-schema: serialize only the declared fields of a typed response model."""
        if not isinstance(model, BaseModel):
            raise TypeError("Agent outputs must be typed Pydantic response models")
        return model.model_dump(mode="json")


@singleton
def get_leakage_guard() -> BenchmarkLeakageGuard:
    return BenchmarkLeakageGuard()
