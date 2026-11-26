"""Prediction history storage.

Endpoints talk to a HistoryRepository and never open connections themselves.
PostgreSQL uses a psycopg connection pool that lives for the whole
application lifetime; SQLite opens a short connection per call, which is
cheap for a local file.
"""

from __future__ import annotations

import logging
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path

import psycopg
from psycopg_pool import ConnectionPool

from sentinelml.config import Settings

logger = logging.getLogger("sentinelml")


class DatabaseError(RuntimeError):
    """A storage operation failed."""


@dataclass(frozen=True)
class HistoryRecord:
    id: int
    timestamp: str
    prediction: int
    label: str
    model: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


class HistoryRepository(ABC):
    @abstractmethod
    def initialize(self) -> None: ...

    @abstractmethod
    def add(self, timestamp: str, prediction: int, label: str, model: str | None = None) -> int: ...

    @abstractmethod
    def recent(self, limit: int) -> list[HistoryRecord]: ...

    @abstractmethod
    def clear(self) -> int: ...

    @abstractmethod
    def ping(self) -> bool: ...

    def close(self) -> None:
        return None


class SQLiteHistoryRepository(HistoryRepository):
    def __init__(self, path: Path):
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def initialize(self) -> None:
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS prediction_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        prediction INTEGER NOT NULL,
                        label TEXT NOT NULL,
                        model TEXT
                    )
                    """
                )
                # Migrate tables created before the model column existed.
                columns = {
                    row[1]
                    for row in connection.execute("PRAGMA table_info(prediction_history)")
                }
                if "model" not in columns:
                    connection.execute("ALTER TABLE prediction_history ADD COLUMN model TEXT")
        except sqlite3.Error as error:
            raise DatabaseError(f"Cannot initialize SQLite history: {error}") from error
        logger.info("Database mode: SQLite | path=%s", self.path)

    def add(self, timestamp: str, prediction: int, label: str, model: str | None = None) -> int:
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    "INSERT INTO prediction_history (timestamp, prediction, label, model) "
                    "VALUES (?, ?, ?, ?)",
                    (timestamp, prediction, label, model),
                )
                return int(cursor.lastrowid)
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to save prediction history: {error}") from error

    def recent(self, limit: int) -> list[HistoryRecord]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT id, timestamp, prediction, label, model FROM prediction_history "
                    "ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to read prediction history: {error}") from error
        return [HistoryRecord(*row) for row in rows]

    def clear(self) -> int:
        try:
            with self._connect() as connection:
                cursor = connection.execute("DELETE FROM prediction_history")
                return cursor.rowcount
        except sqlite3.Error as error:
            raise DatabaseError(f"Failed to clear prediction history: {error}") from error

    def ping(self) -> bool:
        try:
            with self._connect() as connection:
                connection.execute("SELECT 1")
            return True
        except sqlite3.Error:
            return False


class PostgresHistoryRepository(HistoryRepository):
    def __init__(self, database_url: str, min_size: int = 1, max_size: int = 5):
        self.pool = ConnectionPool(
            conninfo=database_url,
            min_size=min_size,
            max_size=max_size,
            open=False,
            # Neon closes idle connections; check before handing one out.
            check=ConnectionPool.check_connection,
            name="sentinelml",
        )

    def initialize(self) -> None:
        try:
            self.pool.open(wait=True, timeout=30)
            with self.pool.connection() as connection:
                database, schema = connection.execute(
                    "SELECT current_database(), current_schema()"
                ).fetchone()
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS prediction_history (
                        id BIGSERIAL PRIMARY KEY,
                        timestamp TEXT NOT NULL,
                        prediction INTEGER NOT NULL,
                        label TEXT NOT NULL,
                        model TEXT
                    )
                    """
                )
                # Migrate tables created before the model column existed.
                connection.execute(
                    "ALTER TABLE prediction_history ADD COLUMN IF NOT EXISTS model TEXT"
                )
        except (psycopg.Error, TimeoutError) as error:
            raise DatabaseError(f"Cannot initialize PostgreSQL history: {error}") from error
        # Never log the connection string: it contains the password.
        logger.info("Database mode: PostgreSQL | database=%s | schema=%s", database, schema)

    def add(self, timestamp: str, prediction: int, label: str, model: str | None = None) -> int:
        try:
            with self.pool.connection() as connection:
                row = connection.execute(
                    "INSERT INTO prediction_history (timestamp, prediction, label, model) "
                    "VALUES (%s, %s, %s, %s) RETURNING id",
                    (timestamp, prediction, label, model),
                ).fetchone()
                return int(row[0])
        except psycopg.Error as error:
            raise DatabaseError(f"Failed to save prediction history: {error}") from error

    def recent(self, limit: int) -> list[HistoryRecord]:
        try:
            with self.pool.connection() as connection:
                rows = connection.execute(
                    "SELECT id, timestamp, prediction, label, model FROM prediction_history "
                    "ORDER BY id DESC LIMIT %s",
                    (limit,),
                ).fetchall()
        except psycopg.Error as error:
            raise DatabaseError(f"Failed to read prediction history: {error}") from error
        return [HistoryRecord(*row) for row in rows]

    def clear(self) -> int:
        try:
            with self.pool.connection() as connection:
                return connection.execute("DELETE FROM prediction_history").rowcount
        except psycopg.Error as error:
            raise DatabaseError(f"Failed to clear prediction history: {error}") from error

    def ping(self) -> bool:
        try:
            with self.pool.connection(timeout=5) as connection:
                connection.execute("SELECT 1")
            return True
        except (psycopg.Error, TimeoutError):
            return False

    def close(self) -> None:
        self.pool.close()


def create_repository(settings: Settings) -> HistoryRepository:
    if settings.database_url:
        return PostgresHistoryRepository(
            settings.database_url,
            min_size=settings.db_pool_min_size,
            max_size=settings.db_pool_max_size,
        )
    return SQLiteHistoryRepository(settings.sqlite_path)
