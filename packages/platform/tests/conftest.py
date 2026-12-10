import os
import uuid
from collections.abc import Iterator
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from psycopg import sql
from pydantic import SecretStr

from sourcetrace_platform.config import BasePlatformSettings
from sourcetrace_platform.db import close_pools, get_connection
from sourcetrace_platform.migrations import apply_all

DEFAULT_TEST_DSN = "postgres://postgres:postgres@localhost:5432/sourcetrace_platform"
_PROTECTED_DB_NAMES = frozenset({"", "postgres", "template0", "template1"})


def _derive_test_database_urls() -> tuple[str, str, str]:
    raw_database_url = os.environ.get("DATABASE_URL")
    raw_admin_url = os.environ.get("ADMIN_DATABASE_URL")
    base_dsn = raw_database_url or raw_admin_url or DEFAULT_TEST_DSN
    parts = urlsplit(base_dsn)
    source_db = parts.path.lstrip("/")

    if source_db in _PROTECTED_DB_NAMES:
        test_db_name = "sourcetrace_platform_test"
    elif source_db.endswith("_test"):
        test_db_name = source_db
    else:
        test_db_name = f"{source_db}_test"

    if test_db_name in _PROTECTED_DB_NAMES:
        raise RuntimeError(f"Refusing to use protected test database name: {test_db_name!r}")
    if raw_database_url:
        live_db = urlsplit(raw_database_url).path.lstrip("/")
        if live_db and not live_db.endswith("_test") and test_db_name == live_db:
            raise RuntimeError(
                f"Refusing to run destructive tests against live database {live_db!r}"
            )

    # Unique per test process so parallel suites never share a database on one server.
    test_db_name = f"{test_db_name.removesuffix('_test')}_{uuid.uuid4().hex[:10]}_test"
    test_dsn = urlunsplit(parts._replace(path=f"/{test_db_name}"))
    admin_dsn = raw_admin_url or urlunsplit(parts._replace(path="/postgres"))
    return test_dsn, admin_dsn, test_db_name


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


@pytest.fixture(scope="session")
def test_database_url() -> Iterator[str]:
    test_dsn, admin_dsn, test_db_name = _derive_test_database_urls()
    _recreate_test_database(admin_dsn, test_db_name)
    prev_database_url = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = test_dsn
    try:
        yield test_dsn
    finally:
        close_pools()
        if prev_database_url is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = prev_database_url
        _drop_test_database(admin_dsn, test_db_name)


@pytest.fixture
def clean_platform_db(
    test_database_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[str]:
    monkeypatch.setenv("DATABASE_URL", test_database_url)
    settings = BasePlatformSettings(env="ci", database_url=SecretStr(test_database_url))
    with get_connection("platform", settings=settings) as conn:
        conn.execute("DROP SCHEMA IF EXISTS platform CASCADE")
        conn.commit()
        apply_all(conn)
    yield test_database_url
    close_pools()
