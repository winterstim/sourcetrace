from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import psycopg
import psycopg_pool
import pytest
from pydantic import ValidationError

from sourcetrace_platform import db as db_mod
from sourcetrace_platform.config import BasePlatformSettings
from sourcetrace_platform.db import close_pools, get_connection


@pytest.mark.parametrize(
    "service_name",
    [
        "extract",
        "ingest_docs",
        "registry_sync",
        "clean_reconcile",
        "mcp_bench",
        "report",
        "llm_adapter",
    ],
)
def test_get_connection_sets_search_path(clean_platform_db: str, service_name: str) -> None:
    settings = BasePlatformSettings(env="ci", database_url=clean_platform_db)  # type: ignore[arg-type]
    with get_connection(service_name, settings=settings) as conn:
        row = conn.execute("SHOW search_path").fetchone()
        assert row is not None
        assert service_name in row[0]
        assert "platform" in row[0]


def test_get_connection_rolls_back_real_postgres_transaction_on_error(
    clean_platform_db: str,
) -> None:
    settings = BasePlatformSettings(env="ci", database_url=clean_platform_db)  # type: ignore[arg-type]
    with get_connection("platform", settings=settings) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS platform.rollback_check (id INT PRIMARY KEY)")
        conn.commit()

    with (
        pytest.raises(psycopg.errors.UndefinedTable),
        get_connection("platform", settings=settings) as conn,
    ):
        conn.execute("INSERT INTO platform.rollback_check (id) VALUES (99)")
        conn.execute("SELECT * FROM platform.does_not_exist")

    with get_connection("platform", settings=settings) as conn:
        row = conn.execute("SELECT count(*) FROM platform.rollback_check WHERE id = 99").fetchone()
        assert row is not None
        assert row[0] == 0


def test_get_connection_retries_transient_operational_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    sleeps: list[float] = []

    fake_conn = MagicMock(spec=psycopg.Connection)
    fake_conn.autocommit = False

    class FakePool:
        closed = False

        @contextmanager
        def connection(self, timeout: float | None = None) -> Any:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise psycopg.OperationalError("neon endpoint waking up")
            yield fake_conn

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(db_mod, "_get_or_create_pool", lambda _dsn: FakePool())
    monkeypatch.setattr(db_mod.time, "sleep", sleeps.append)

    with get_connection("extract", dsn="postgres://postgres:postgres@localhost/db") as conn:
        assert conn is fake_conn

    assert attempts == 3
    assert sleeps == [1.0, 2.0]
    close_pools()


def test_get_connection_retries_pool_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    sleeps: list[float] = []

    fake_conn = MagicMock(spec=psycopg.Connection)
    fake_conn.autocommit = False

    class TimeoutThenOkPool:
        closed = False

        @contextmanager
        def connection(self, timeout: float | None = None) -> Any:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise psycopg_pool.PoolTimeout("pool exhausted during wakeup")
            yield fake_conn

    monkeypatch.setattr(db_mod, "_get_or_create_pool", lambda _dsn: TimeoutThenOkPool())
    monkeypatch.setattr(db_mod.time, "sleep", sleeps.append)

    with get_connection("extract", dsn="postgres://postgres:postgres@localhost/db") as conn:
        assert conn is fake_conn

    assert attempts == 2
    assert sleeps == [1.0]


def test_get_connection_raises_after_max_retries_and_does_not_retry_caller_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    class AlwaysFailingPool:
        closed = False

        @contextmanager
        def connection(self, timeout: float | None = None) -> Any:
            raise psycopg.OperationalError("still down")
            yield  # pragma: no cover

    monkeypatch.setattr(db_mod, "_get_or_create_pool", lambda _dsn: AlwaysFailingPool())
    monkeypatch.setattr(db_mod.time, "sleep", sleeps.append)

    with (
        pytest.raises(psycopg.OperationalError, match="still down"),
        get_connection("extract", dsn="postgres://postgres:postgres@localhost/db"),
    ):
        pass

    assert sleeps == [1.0, 2.0, 4.0]

    caller_attempts = 0
    fake_conn = MagicMock(spec=psycopg.Connection)
    fake_conn.autocommit = False

    class HealthyPool:
        closed = False

        @contextmanager
        def connection(self, timeout: float | None = None) -> Any:
            nonlocal caller_attempts
            caller_attempts += 1
            yield fake_conn

    monkeypatch.setattr(db_mod, "_get_or_create_pool", lambda _dsn: HealthyPool())

    with (
        pytest.raises(psycopg.errors.ProgrammingError, match="bad sql"),
        get_connection("extract", dsn="postgres://postgres:postgres@localhost/db"),
    ):
        raise psycopg.errors.ProgrammingError("bad sql")

    assert caller_attempts == 1


@pytest.mark.parametrize(
    "bad_service_name",
    ["", "Extract", "123svc", "bad-name", "bad;DROP TABLE x", "svc name"],
)
def test_get_connection_rejects_invalid_service_name(
    monkeypatch: pytest.MonkeyPatch,
    bad_service_name: str,
) -> None:
    called = False

    def fail_resolve(*_args: object, **_kwargs: object) -> str:
        nonlocal called
        called = True
        return ""

    monkeypatch.setattr(db_mod, "_resolve_dsn", fail_resolve)

    with (
        pytest.raises(ValueError, match="Invalid service_name"),
        get_connection(bad_service_name),
    ):
        pass

    assert called is False


def test_get_connection_does_not_retry_programming_error_during_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    sleeps: list[float] = []
    exit_calls: list[type[BaseException] | None] = []
    fake_conn = MagicMock(spec=psycopg.Connection)
    fake_conn.autocommit = False

    def fail_search_path(_conn: Any, _service_name: str) -> None:
        raise psycopg.errors.ProgrammingError("invalid identifier syntax")

    class _FakeConnCM:
        def __enter__(self) -> Any:
            return fake_conn

        def __exit__(self, exc_type: type[BaseException] | None, *_args: object) -> None:
            exit_calls.append(exc_type)

    class HealthyPool:
        closed = False

        def connection(self, timeout: float | None = None) -> _FakeConnCM:
            nonlocal attempts
            attempts += 1
            return _FakeConnCM()

    monkeypatch.setattr(db_mod, "_get_or_create_pool", lambda _dsn: HealthyPool())
    monkeypatch.setattr(db_mod, "_configure_search_path", fail_search_path)
    monkeypatch.setattr(db_mod.time, "sleep", sleeps.append)

    with (
        pytest.raises(psycopg.errors.ProgrammingError, match="invalid identifier"),
        get_connection("extract", dsn="postgres://postgres:postgres@localhost/db"),
    ):
        pass

    assert attempts == 1
    assert sleeps == []
    assert exit_calls == [psycopg.errors.ProgrammingError]


def test_get_connection_missing_database_url_raises_validation_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)

    with (
        pytest.raises(ValidationError, match="database_url"),
        get_connection("platform"),
    ):
        pass


def test_close_pools_closes_open_pools_and_is_idempotent() -> None:
    close_pools()

    class FakePool:
        def __init__(self) -> None:
            self.closed = False
            self.close_calls = 0

        def close(self) -> None:
            self.closed = True
            self.close_calls += 1

    open_pool = FakePool()
    already_closed = FakePool()
    already_closed.closed = True

    with db_mod._POOLS_LOCK:
        db_mod._POOLS["dsn1"] = open_pool  # type: ignore[assignment]
        db_mod._POOLS["dsn2"] = already_closed  # type: ignore[assignment]

    close_pools()
    assert open_pool.closed is True
    assert open_pool.close_calls == 1
    assert already_closed.close_calls == 0

    close_pools()
    assert open_pool.close_calls == 1


def test_pool_key_hashes_dsn_and_retry_log_redacts_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    close_pools()
    secret_pw = "poolSecretPass!99"
    dsn = f"postgres://appuser:{secret_pw}@localhost:5432/sourcetrace"

    created_pools: list[object] = []

    class DummyPool:
        closed = False
        check_connection = staticmethod(lambda _conn: None)

        def __init__(self, **_kwargs: object) -> None:
            created_pools.append(self)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(db_mod.psycopg_pool, "ConnectionPool", DummyPool)
    db_mod._get_or_create_pool(dsn)

    with db_mod._POOLS_LOCK:
        keys = list(db_mod._POOLS.keys())
    assert len(keys) == 1
    assert secret_pw not in keys[0]
    assert keys[0] == db_mod._pool_key(dsn)
    close_pools()

    logged_warnings: list[tuple[str, dict[str, object]]] = []

    class SpyLogger:
        def warning(self, event: str, **kwargs: object) -> None:
            logged_warnings.append((event, kwargs))

    attempts = 0
    fake_conn = MagicMock(spec=psycopg.Connection)
    fake_conn.autocommit = False

    class RetryPool:
        closed = False

        @contextmanager
        def connection(self, timeout: float | None = None) -> Any:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise psycopg.OperationalError(f"failed with bare {secret_pw} and {dsn}")
            yield fake_conn

    monkeypatch.setattr(db_mod, "_get_or_create_pool", lambda _dsn: RetryPool())
    monkeypatch.setattr(db_mod, "_logger", SpyLogger())
    monkeypatch.setattr(db_mod.time, "sleep", lambda _delay: None)

    with get_connection("extract", dsn=dsn):
        pass

    assert len(logged_warnings) == 1
    event, kwargs = logged_warnings[0]
    assert event == "db_connect_retry"
    assert secret_pw not in str(kwargs["error"])
    assert "***REDACTED***" in str(kwargs["error"])
