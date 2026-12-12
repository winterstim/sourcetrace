import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
import structlog
from psycopg import sql
from pydantic import SecretStr

from mcp_bench.config import MCPBenchSettings
from sourcetrace_platform.db import close_pools, get_connection
from sourcetrace_platform.migrations import apply_all

DEFAULT_ADMIN_BASE = "postgres://postgres:postgres@localhost:5432/postgres"
# Unique per test process so parallel suites never share a database on one server.
TEST_DB_NAME = f"sourcetrace_mcp_bench_test_{uuid.uuid4().hex[:10]}"
REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN_MANIFEST_PATH = REPO_ROOT / "fixtures" / "golden_bench" / "manifest.json"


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
def reset_structlog_after_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    yield
    structlog.reset_defaults()


@pytest.fixture(scope="session")
def mcp_bench_test_db_url() -> Iterator[str]:
    test_dsn, admin_dsn = _derive_test_and_admin_urls()
    _recreate_test_database(admin_dsn, TEST_DB_NAME)
    prev_database_url = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = test_dsn
    try:
        settings = MCPBenchSettings(env="ci", database_url=SecretStr(test_dsn))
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
def clean_mcp_bench_db(
    mcp_bench_test_db_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[MCPBenchSettings]:
    monkeypatch.setenv("DATABASE_URL", mcp_bench_test_db_url)
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    settings = MCPBenchSettings(
        env="ci",
        database_url=SecretStr(mcp_bench_test_db_url),
        data_dir=data_dir,
        artifacts_dir=tmp_path / "artifacts",
    )
    with get_connection("mcp_bench", settings=settings) as conn:
        conn.execute(
            "TRUNCATE TABLE mcp_bench.tool_events, mcp_bench.doc_results, "
            "mcp_bench.bench_runs, platform.pipeline_runs"
        )
        conn.commit()
    yield settings
    close_pools()


@pytest.fixture
def golden_manifest_path() -> Path:
    return GOLDEN_MANIFEST_PATH


@pytest.fixture(autouse=True)
def _reset_llm_adapter_process_state() -> Iterator[None]:
    """Circuit breakers and format memory are per-process; isolate every test."""
    from llm_adapter.breaker import reset_breakers
    from llm_adapter.drivers import reset_compat_format_memory

    reset_breakers()
    reset_compat_format_memory()
    yield
    reset_breakers()
    reset_compat_format_memory()


@pytest.fixture(autouse=True)
def _llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the LLM wire protocol and clear any ambient LLM settings for every test."""
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    for var in ("LLM_MODEL", "LLM_API_KEY", "LLM_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
