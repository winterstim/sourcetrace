import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from psycopg import sql
from pydantic import SecretStr

from ingest_docs.config import IngestDocsSettings
from sourcetrace_platform.db import close_pools, get_connection
from sourcetrace_platform.migrations import apply_all

DEFAULT_ADMIN_DSN = "postgres://postgres:postgres@localhost:5432/postgres"
# Unique per test process so parallel suites never share a database on one server.
TEST_DB_NAME = f"sourcetrace_ingest_docs_test_{uuid.uuid4().hex[:10]}"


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


@pytest.fixture(scope="session")
def ingest_test_dsn() -> Iterator[str]:
    test_dsn, admin_dsn = _derive_test_dsns()
    _recreate_database(admin_dsn, TEST_DB_NAME)
    try:
        yield test_dsn
    finally:
        close_pools()
        _drop_database(admin_dsn, TEST_DB_NAME)


@pytest.fixture
def clean_ingest_env(
    ingest_test_dsn: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[IngestDocsSettings]:
    monkeypatch.setenv("DATABASE_URL", ingest_test_dsn)
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("SEC_USER_AGENT", "SourceTraceTestUnit/1.0 test-role@example.test")

    settings = IngestDocsSettings(
        env="ci",
        database_url=SecretStr(ingest_test_dsn),
        data_dir=data_dir,
        sec_user_agent=SecretStr("SourceTraceTestUnit/1.0 test-role@example.test"),
    )
    with get_connection("platform", settings=settings) as conn:
        conn.execute("DROP SCHEMA IF EXISTS ingest_docs CASCADE")
        conn.execute("DROP SCHEMA IF EXISTS platform CASCADE")
        conn.commit()
        apply_all(conn)

    yield settings
    close_pools()
