import os
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from pydantic import SecretStr

from extract.config import ExtractSettings
from extract.models import DocumentInput
from sourcetrace_platform.db import close_pools, get_connection
from sourcetrace_platform.migrations import apply_all

DEFAULT_ADMIN_DSN = "postgres://postgres:postgres@localhost:5432/postgres"
# Unique per test process so parallel suites never share a database on one server.
TEST_DB_NAME = f"sourcetrace_extract_test_{uuid.uuid4().hex[:10]}"
REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN_MANIFEST_PATH = REPO_ROOT / "fixtures" / "golden_bench" / "manifest.json"


def _derive_test_dsns() -> tuple[str, str]:
    raw_admin = os.environ.get("ADMIN_DATABASE_URL")
    raw_db = os.environ.get("DATABASE_URL")
    base_dsn = raw_admin or raw_db or DEFAULT_ADMIN_DSN
    parts = urlsplit(base_dsn)
    admin_dsn = raw_admin or urlunsplit(parts._replace(path="/postgres"))
    test_dsn = urlunsplit(parts._replace(path=f"/{TEST_DB_NAME}"))
    return test_dsn, admin_dsn


def _recreate_database(admin_dsn: str, db_name: str) -> None:
    _drop_database(admin_dsn, db_name)
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=5) as admin_conn:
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
def extract_test_dsn() -> Iterator[str]:
    test_dsn, admin_dsn = _derive_test_dsns()
    _recreate_database(admin_dsn, TEST_DB_NAME)
    try:
        yield test_dsn
    finally:
        close_pools()
        _drop_database(admin_dsn, TEST_DB_NAME)


@pytest.fixture
def clean_extract_env(
    extract_test_dsn: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[ExtractSettings]:
    monkeypatch.setenv("DATABASE_URL", extract_test_dsn)
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-extract-placeholder")

    settings = ExtractSettings(
        env="ci",
        database_url=SecretStr(extract_test_dsn),
        data_dir=data_dir,
        openai_api_key=SecretStr("sk-test-extract-placeholder"),
    )
    with get_connection("platform", settings=settings) as conn:
        for schema_name in ("extract", "ingest_docs", "llm_adapter", "platform"):
            conn.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema_name))
            )
        conn.commit()
        apply_all(conn)

    try:
        yield settings
    finally:
        close_pools()


@pytest.fixture
def seed_docs(clean_extract_env: ExtractSettings) -> Callable[[list[DocumentInput]], None]:
    def _seed(docs: list[DocumentInput]) -> None:
        seed_ingest_documents(clean_extract_env, docs)

    return _seed


@pytest.fixture
def golden_manifest_path() -> Path:
    return GOLDEN_MANIFEST_PATH


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


def _repo_relative(path: Path | None) -> str | None:
    if path is None:
        return None
    if path.is_relative_to(REPO_ROOT):
        return path.relative_to(REPO_ROOT).as_posix()
    return str(path)


def seed_ingest_documents(settings: ExtractSettings, docs: list[DocumentInput]) -> None:
    """Seed ingest_docs.ingest_runs and ingest_docs.documents rows for test fixtures."""
    ingest_run_id = uuid4()
    with get_connection("ingest_docs", settings=settings) as conn:
        conn.execute(
            """
            INSERT INTO ingest_docs.ingest_runs
                (run_id, doc_source, config_hash, seed, status, started_at, finished_at)
            VALUES (%s, 'all', 'test-seed', 42, 'completed', %s, %s)
            """,
            (ingest_run_id, datetime.now(UTC), datetime.now(UTC)),
        )
        for doc in docs:
            byte_size = doc.file_path.stat().st_size if doc.file_path.exists() else 128
            rel_or_abs = str(doc.file_path)
            if doc.file_path.is_relative_to(settings.ingest_root().resolve()):
                rel_or_abs = doc.file_path.relative_to(settings.ingest_root().resolve()).as_posix()
            elif doc.file_path.is_relative_to(REPO_ROOT):
                rel_or_abs = doc.file_path.relative_to(REPO_ROOT).as_posix()
            conn.execute(
                """
                INSERT INTO ingest_docs.documents (
                    doc_id, doc_type, mime_type, file_path, byte_size, page_count,
                    source_uri, locale_hint, ground_truth_path, first_seen_run_id
                )
                VALUES (%s, %s, %s, %s, %s, 1, %s, %s, %s, %s)
                ON CONFLICT (doc_id) DO NOTHING
                """,
                (
                    doc.doc_id,
                    doc.doc_type,
                    doc.mime_type,
                    rel_or_abs,
                    byte_size,
                    f"file://{doc.file_path.name}",
                    doc.locale_hint or "en_US",
                    _repo_relative(doc.ground_truth_path),
                    ingest_run_id,
                ),
            )
        conn.commit()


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
