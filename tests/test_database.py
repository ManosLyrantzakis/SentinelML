import os
from unittest.mock import MagicMock

import psycopg
import pytest

from sentinelml.config import Settings
from sentinelml.database import (
    DatabaseError,
    PostgresHistoryRepository,
    SQLiteHistoryRepository,
    create_repository,
)


@pytest.fixture
def sqlite_repo(tmp_path):
    repo = SQLiteHistoryRepository(tmp_path / "history.db")
    repo.initialize()
    return repo


def test_sqlite_add_and_recent_newest_first(sqlite_repo):
    first = sqlite_repo.add("2026-01-01T00:00:00+00:00", 0, "Normal")
    second = sqlite_repo.add("2026-01-01T00:00:01+00:00", 1, "Attack")

    records = sqlite_repo.recent(10)

    assert [r.id for r in records] == [second, first]
    assert records[0].label == "Attack"


def test_sqlite_recent_respects_limit(sqlite_repo):
    for i in range(5):
        sqlite_repo.add(f"t{i}", 0, "Normal")
    assert len(sqlite_repo.recent(3)) == 3


def test_sqlite_clear_returns_deleted_count(sqlite_repo):
    sqlite_repo.add("t", 0, "Normal")
    sqlite_repo.add("t", 1, "Attack")
    assert sqlite_repo.clear() == 2
    assert sqlite_repo.recent(10) == []


def test_sqlite_initialize_is_idempotent(sqlite_repo):
    sqlite_repo.add("t", 0, "Normal")
    sqlite_repo.initialize()
    assert len(sqlite_repo.recent(10)) == 1


def test_sqlite_errors_are_wrapped(tmp_path):
    # A directory cannot be opened as a database file.
    repo = SQLiteHistoryRepository(tmp_path)
    with pytest.raises(DatabaseError):
        repo.add("t", 0, "Normal")
    assert repo.ping() is False


def test_factory_picks_backend(tmp_path):
    assert isinstance(
        create_repository(Settings(sqlite_path=tmp_path / "h.db")),
        SQLiteHistoryRepository,
    )
    postgres = create_repository(Settings(database_url="postgresql://u:p@localhost/db"))
    assert isinstance(postgres, PostgresHistoryRepository)
    postgres.close()


def postgres_repo_with_mock_connection():
    repo = PostgresHistoryRepository("postgresql://u:p@localhost/db")
    connection = MagicMock()
    repo.pool = MagicMock()
    repo.pool.connection.return_value.__enter__.return_value = connection
    return repo, connection


def test_postgres_add_uses_pool_and_returns_id():
    repo, connection = postgres_repo_with_mock_connection()
    connection.execute.return_value.fetchone.return_value = (42,)

    assert repo.add("t", 1, "Attack") == 42
    sql, params = connection.execute.call_args.args
    assert "RETURNING id" in sql
    assert params == ("t", 1, "Attack", None)


def test_postgres_errors_are_wrapped():
    repo, connection = postgres_repo_with_mock_connection()
    connection.execute.side_effect = psycopg.OperationalError("connection lost")

    with pytest.raises(DatabaseError, match="connection lost"):
        repo.recent(5)


@pytest.mark.skipif(
    not os.getenv("TEST_DATABASE_URL"),
    reason="set TEST_DATABASE_URL to run against a real PostgreSQL database",
)
def test_postgres_round_trip():
    repo = PostgresHistoryRepository(os.environ["TEST_DATABASE_URL"])
    try:
        repo.initialize()
        new_id = repo.add("2026-01-01T00:00:00+00:00", 1, "Attack")
        assert repo.recent(1)[0].id == new_id
        assert repo.ping()
    finally:
        repo.close()


def test_sqlite_stores_model_name(sqlite_repo):
    sqlite_repo.add("t", 1, "Attack", model="xgboost")
    assert sqlite_repo.recent(1)[0].model == "xgboost"


def test_sqlite_migrates_table_without_model_column(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    connection = sqlite3.connect(path)
    with connection:
        connection.execute(
            "CREATE TABLE prediction_history (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "timestamp TEXT NOT NULL, prediction INTEGER NOT NULL, label TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO prediction_history (timestamp, prediction, label) "
            "VALUES (?, ?, ?)",
            ("old", 0, "Normal"),
        )
    connection.close()

    repo = SQLiteHistoryRepository(path)
    repo.initialize()
    repo.add("new", 1, "Attack", model="random_forest")

    records = repo.recent(10)
    assert [(r.timestamp, r.model) for r in records] == [
        ("new", "random_forest"),
        ("old", None),
    ]
