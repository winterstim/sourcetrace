import os
import uuid
from collections.abc import Iterator
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
import structlog
from psycopg import sql
from pydantic import SecretStr

from sourcetrace_platform.config import BasePlatformSettings
from sourcetrace_platform.db import close_pools, get_connection
from sourcetrace_platform.migrations import apply_all

DEFAULT_ADMIN_BASE = "postgres://postgres:postgres@localhost:5432/postgres"
# Unique per test process so parallel suites never share a database on one server.
TEST_DB_NAME = f"sourcetrace_llm_adapter_test_{uuid.uuid4().hex[:10]}"


def _derive_test_and_admin_urls() -> tuple[str, str]:
    raw_admin_url = os.environ.get("ADMIN_DATABASE_URL")
    raw_database_url = os.environ.get("DATABASE_URL")
    base_dsn = raw_admin_url or raw_database_url or DEFAULT_ADMIN_BASE
    parts = urlsplit(base_dsn)
    test_dsn = urlunsplit(parts._replace(path=f"/{TEST_DB_NAME}"))
    admin_dsn = raw_admin_url or urlunsplit(parts._replace(path="/postgres"))
    return test_dsn, admin_dsn


def _recreate_test_database(admin_dsn: str, db_name: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=5) as admin_conn:
        admin_conn.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid()",
            (db_name,),
        )
        admin_conn.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(db_name)))
        admin_conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))


def _drop_test_database(admin_dsn: str, db_name: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=5) as admin_conn:
        admin_conn.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid()",
            (db_name,),
        )
        admin_conn.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(db_name)))


@pytest.fixture(autouse=True)
def reset_structlog_after_test() -> Iterator[None]:
    yield
    structlog.reset_defaults()


@pytest.fixture(scope="session")
def test_database_url() -> Iterator[str]:
    test_dsn, admin_dsn = _derive_test_and_admin_urls()
    _recreate_test_database(admin_dsn, TEST_DB_NAME)
    prev_database_url = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = test_dsn
    try:
        settings = BasePlatformSettings(env="ci", database_url=SecretStr(test_dsn))
        with get_connection("platform", settings=settings) as conn:
            apply_all(conn)
        close_pools()
        yield test_dsn
    finally:
        close_pools()
        if prev_database_url is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = prev_database_url
        _drop_test_database(admin_dsn, TEST_DB_NAME)


@pytest.fixture
def clean_llm_adapter_db(
    test_database_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[str]:
    monkeypatch.setenv("DATABASE_URL", test_database_url)
    settings = BasePlatformSettings(env="ci", database_url=SecretStr(test_database_url))
    with get_connection("llm_adapter", settings=settings) as conn:
        conn.execute("TRUNCATE TABLE llm_adapter.call_log, platform.pipeline_runs")
        conn.commit()
    yield test_database_url
    close_pools()


@pytest.fixture
def isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "DATABASE_URL",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "MUSE_API_KEY",
        "MODEL_API_KEY",
        "MUSE_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def _reset_llm_adapter_process_state() -> Iterator[None]:
    """Circuit breakers and Muse format memory are per-process; isolate every test."""
    from llm_adapter.breaker import reset_breakers
    from llm_adapter.drivers import reset_muse_format_memory

    reset_breakers()
    reset_muse_format_memory()
    yield
    reset_breakers()
    reset_muse_format_memory()
