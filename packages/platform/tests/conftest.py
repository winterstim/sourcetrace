import os
from collections.abc import Iterator
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from psycopg import sql

from sourcetrace_platform.config import BasePlatformSettings
from sourcetrace_platform.db import close_pools, get_connection
from sourcetrace_platform.migrations import apply_all

DEFAULT_TEST_DSN = "postgres://postgres:postgres@localhost:5432/sourcetrace_platform"


def _ensure_test_database(dsn: str) -> tuple[str, bool]:
    try:
        with psycopg.connect(dsn, connect_timeout=5):
            return dsn, False
    except psycopg.OperationalError as exc:
        if "does not exist" not in str(exc):
            raise
        parts = urlsplit(dsn)
        db_name = parts.path.lstrip("/") or "sourcetrace_platform"
        admin_dsn = urlunsplit(parts._replace(path="/postgres"))
        with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=5) as admin_conn:
            exists = admin_conn.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s", (db_name,)
            ).fetchone()
            if exists is None:
                admin_conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))
        return dsn, True


def _drop_test_database(dsn: str) -> None:
    parts = urlsplit(dsn)
    db_name = parts.path.lstrip("/") or "sourcetrace_platform"
    admin_dsn = urlunsplit(parts._replace(path="/postgres"))
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=5) as admin_conn:
        admin_conn.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid()",
            (db_name,),
        )
        admin_conn.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(db_name)))


@pytest.fixture(scope="session")
def pg_dsn() -> Iterator[str]:
    raw_dsn = os.environ.get("DATABASE_URL") or DEFAULT_TEST_DSN
    dsn, created = _ensure_test_database(raw_dsn)
    try:
        yield dsn
    finally:
        close_pools()
        if created:
            _drop_test_database(dsn)


@pytest.fixture
def clean_platform_db(pg_dsn: str) -> Iterator[str]:
    settings = BasePlatformSettings(env="ci", database_url=pg_dsn)  # type: ignore[arg-type]
    with get_connection("platform", settings=settings) as conn:
        conn.execute("DROP SCHEMA IF EXISTS platform CASCADE")
        conn.commit()
        apply_all(conn)
    yield pg_dsn
    close_pools()
