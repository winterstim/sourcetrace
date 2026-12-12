import os
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import psycopg
import pytest
import structlog
from psycopg import sql
from pydantic import SecretStr

from clean_reconcile.config import CleanReconcileSettings
from sourcetrace_platform.db import close_pools, get_connection
from sourcetrace_platform.migrations import apply_all

DEFAULT_ADMIN_DSN = "postgres://postgres:postgres@localhost:5432/postgres"
# Unique per test process so parallel suites never share a database on one server.
TEST_DB_NAME = f"sourcetrace_clean_reconcile_test_{uuid.uuid4().hex[:10]}"


def _derive_test_dsns() -> tuple[str, str]:
    raw_admin = os.environ.get("ADMIN_DATABASE_URL")
    raw_db = os.environ.get("DATABASE_URL")
    base_dsn = raw_admin or raw_db or DEFAULT_ADMIN_DSN
    parts = urlsplit(base_dsn)
    admin_dsn = raw_admin or urlunsplit(parts._replace(path="/postgres"))
    test_dsn = urlunsplit(parts._replace(path=f"/{TEST_DB_NAME}"))
    return test_dsn, admin_dsn


def _recreate_database(admin_dsn: str, db_name: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=5) as admin_conn:
        admin_conn.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid()",
            (db_name,),
        )
        admin_conn.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(db_name)))
        admin_conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))


def _drop_database(admin_dsn: str, db_name: str) -> None:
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
def clean_reconcile_test_dsn() -> Iterator[str]:
    test_dsn, admin_dsn = _derive_test_dsns()
    _recreate_database(admin_dsn, TEST_DB_NAME)
    try:
        yield test_dsn
    finally:
        close_pools()
        _drop_database(admin_dsn, TEST_DB_NAME)


@pytest.fixture
def clean_reconcile_env(
    clean_reconcile_test_dsn: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[CleanReconcileSettings]:
    monkeypatch.setenv("DATABASE_URL", clean_reconcile_test_dsn)
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")

    settings = CleanReconcileSettings(
        env="ci",
        database_url=SecretStr(clean_reconcile_test_dsn),
        data_dir=data_dir,
    )
    with get_connection("platform", settings=settings) as conn:
        for schema in (
            "clean_reconcile",
            "registry_sync",
            "ingest_docs",
            "llm_adapter",
            "platform",
        ):
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))
        conn.commit()
        apply_all(conn)

    yield settings
    close_pools()


@pytest.fixture
def seeded_companies(clean_reconcile_env: CleanReconcileSettings) -> list[tuple[int, str, str]]:
    companies = [
        (1, "sec_edgar", "0000320193", "Apple Inc.", "apple", "US"),
        (2, "sec_edgar", "0000789019", "Microsoft Corporation", "microsoft", "US"),
        (3, "sec_edgar", "0001652044", "Alphabet Inc.", "alphabet", "US"),
        (4, "sec_edgar", "0001018724", "Amazon.com, Inc.", "amazon com", "US"),
        (5, "sec_edgar", "0001045810", "NVIDIA Corporation", "nvidia", "US"),
        (6, "companies_house", "00102498", "BP P.L.C.", "bp", "UK"),
        (7, "companies_house", "00041424", "Unilever PLC", "unilever", "UK"),
        (8, "companies_house", "04366849", "Shell plc", "shell", "UK"),
        (9, "companies_house", "00445790", "Tesco PLC", "tesco", "UK"),
        (10, "companies_house", "03888792", "GSK plc", "gsk", "UK"),
    ]
    seed_run_id = uuid4()
    now = datetime.now(UTC)
    with (
        get_connection("clean_reconcile", settings=clean_reconcile_env) as conn,
        conn.transaction(),
    ):
        conn.execute(
            """
            INSERT INTO registry_sync.sync_status (
                run_id, source, status, started_at, finished_at,
                entities_requested, entities_succeeded, entities_skipped_unchanged,
                entities_failed, facts_upserted, requests_made, rate_limit_429_count,
                error_summary, config_snapshot
            )
            VALUES (%s, 'all', 'completed', %s, %s, %s, %s, 0, 0, 0, 0, 0, NULL, '{}'::jsonb)
            """,
            (seed_run_id, now, now, len(companies), len(companies)),
        )
        for cid, source, ext_id, legal, norm, jur in companies:
            conn.execute(
                """
                INSERT INTO registry_sync.companies (
                    id, source, external_id, legal_name, normalized_name, jurisdiction,
                    status, source_url, raw_hash, synced_at, last_run_id
                )
                VALUES (%s, %s, %s, %s, %s, %s, 'active', %s, %s, %s, %s)
                """,
                (
                    cid,
                    source,
                    ext_id,
                    legal,
                    norm,
                    jur,
                    f"https://registry.example.test/{source}/{ext_id}",
                    f"{cid:064x}",
                    now,
                    seed_run_id,
                ),
            )
    return [(c[0], c[3], c[5]) for c in companies]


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
