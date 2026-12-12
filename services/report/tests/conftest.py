import hashlib
import json
import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID, uuid4

import psycopg
import pytest
import structlog
from PIL import Image, ImageDraw
from psycopg import sql
from pydantic import SecretStr

from core_verify import GUARD_VERSION
from report.config import ReportSettings
from sourcetrace_platform.db import close_pools, get_connection
from sourcetrace_platform.migrations import apply_all

DEFAULT_ADMIN_DSN = "postgres://postgres:postgres@localhost:5432/postgres"
# Unique per test process so parallel suites never share a database on one server.
TEST_DB_NAME = f"sourcetrace_report_test_{uuid.uuid4().hex[:10]}"
UPSTREAM_TABLES = (
    "extract.review_queue",
    "extract.citations",
    "extract.verified_extractions",
    "extract.document_pages",
    "extract.extraction_runs",
    "ingest_docs.run_documents",
    "ingest_docs.documents",
    "ingest_docs.ingest_runs",
    "clean_reconcile.reconciliation_reports",
    "clean_reconcile.quarantined_records",
    "clean_reconcile.loaded_records",
    "clean_reconcile.batches",
    "registry_sync.company_facts",
    "registry_sync.companies",
    "registry_sync.sync_status",
    "mcp_bench.tool_events",
    "mcp_bench.doc_results",
    "mcp_bench.bench_runs",
    "report.publish_runs",
    "platform.pipeline_runs",
)


def _derive_dsns() -> tuple[str, str]:
    raw_admin = os.environ.get("ADMIN_DATABASE_URL")
    raw_db = os.environ.get("DATABASE_URL")
    base = raw_admin or raw_db or DEFAULT_ADMIN_DSN
    parts = urlsplit(base)
    admin = raw_admin or urlunsplit(parts._replace(path="/postgres"))
    test = urlunsplit(parts._replace(path=f"/{TEST_DB_NAME}"))
    return test, admin


def _terminate_and_drop(admin_dsn: str, create: bool) -> None:
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=5) as admin:
        admin.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid()",
            (TEST_DB_NAME,),
        )
        admin.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(TEST_DB_NAME)))
        if create:
            admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(TEST_DB_NAME)))


@pytest.fixture(autouse=True)
def reset_structlog_after_test() -> Iterator[None]:
    yield
    structlog.reset_defaults()


@pytest.fixture(scope="session")
def report_test_dsn() -> Iterator[str]:
    test_dsn, admin_dsn = _derive_dsns()
    _terminate_and_drop(admin_dsn, create=True)
    try:
        with psycopg.connect(test_dsn, autocommit=True) as conn:
            apply_all(conn)
        yield test_dsn
    finally:
        close_pools()
        _terminate_and_drop(admin_dsn, create=False)


def make_png(path: Path, size: tuple[int, int] = (1700, 2200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, "white")
    ImageDraw.Draw(image).rectangle((100, 100, 900, 300), outline="black", width=4)
    image.save(path, format="PNG")


@dataclass(slots=True)
class Seeder:
    """Inserts upstream rows directly with SQL so the report views read realistic data."""

    dsn: str
    data_dir: Path
    ingest_run_id: UUID = field(default_factory=uuid4)
    _ready: bool = False

    def _exec(self, query: str, params: tuple[object, ...] = ()) -> None:
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            conn.execute(query, params)

    def _ensure_ingest_run(self) -> None:
        if self._ready:
            return
        self._exec(
            "INSERT INTO ingest_docs.ingest_runs (run_id, doc_source, config_hash, status) "
            "VALUES (%s, 'all', 'h', 'completed')",
            (self.ingest_run_id,),
        )
        self._ready = True

    def document(
        self,
        name: str,
        pages: int = 1,
        with_png: bool = True,
        *,
        mime_type: str = "application/pdf",
        form_type: str | None = None,
    ) -> str:
        self._ensure_ingest_run()
        doc_id = hashlib.sha256(name.encode()).hexdigest()
        extension = "pdf" if mime_type == "application/pdf" else "html"
        self._exec(
            "INSERT INTO ingest_docs.documents (doc_id, doc_type, mime_type, file_path, byte_size, "
            "page_count, source_uri, form_type, first_seen_run_id) "
            "VALUES (%s, 'synthetic_invoice', %s, %s, 10, %s, %s, %s, %s)",
            (
                doc_id,
                mime_type,
                f"synthetic/{doc_id}.{extension}",
                pages,
                f"synthetic://{name}",
                form_type,
                self.ingest_run_id,
            ),
        )
        doc_run_id = uuid4()
        self._exec(
            "INSERT INTO extract.extraction_runs (doc_run_id, run_id, doc_id, extractor_id, "
            "schema_version, status) VALUES (%s, %s, %s, 'x', 'v1', 'completed')",
            (doc_run_id, uuid4(), doc_id),
        )
        self.doc_runs[doc_id] = doc_run_id
        for page in range(1, pages + 1):
            relative = f"artifacts/pages/{doc_id}_p{page}.png"
            self._exec(
                "INSERT INTO extract.document_pages (doc_id, page_num, width_pt, height_pt, "
                "rotation_applied, ocr_used, tokens_sha256, image_path) "
                "VALUES (%s, %s, 612, 792, 0, false, %s, %s)",
                (doc_id, page, "0" * 64, relative),
            )
            if with_png:
                make_png(self.data_dir / relative)
        return doc_id

    doc_runs: dict[str, UUID] = field(default_factory=dict)

    def value(
        self,
        doc_id: str,
        field_path: str,
        value_raw: str,
        *,
        page: int = 1,
        bbox: tuple[float, float, float, float] = (0.1, 0.1, 0.4, 0.2),
        cited: bool = True,
        normalized: object = None,
        currency: str | None = None,
        guard: str | None = GUARD_VERSION,
    ) -> UUID:
        extraction_id = uuid4()
        self._exec(
            "INSERT INTO extract.verified_extractions (extraction_id, doc_run_id, doc_id, "
            "doc_type, schema_version, field_path, value_raw, value_normalized, value_type, "
            "currency, guard_version) "
            "VALUES (%s, %s, %s, 'synthetic_invoice', 'v1', %s, %s, %s::jsonb, 'string', %s, %s)",
            (
                extraction_id,
                self.doc_runs[doc_id],
                doc_id,
                field_path,
                value_raw,
                json.dumps(value_raw if normalized is None else normalized),
                currency,
                guard,
            ),
        )
        if cited:
            self._exec(
                "INSERT INTO extract.citations (citation_id, extraction_id, doc_id, page_num, "
                "bbox_norm, token_ids, source_quote, match_method, match_score) "
                "VALUES (%s, %s, %s, %s, %s::real[], '{}', %s, 'exact', 1.0)",
                (uuid4(), extraction_id, doc_id, page, list(bbox), value_raw),
            )
        return extraction_id

    def metadata_value(
        self,
        doc_id: str,
        field_path: str,
        value_raw: str,
        detail: str | None = "SEC EDGAR metadata (accession 0000900001-26-000010, form 10-K)",
    ) -> UUID:
        extraction_id = uuid4()
        self._exec(
            "INSERT INTO extract.verified_extractions (extraction_id, doc_run_id, doc_id, "
            "doc_type, schema_version, field_path, value_raw, value_normalized, value_type, "
            "currency, provenance, provenance_detail) "
            "VALUES (%s, %s, %s, 'synthetic_invoice', 'v1', %s, %s, %s::jsonb, 'string', NULL, "
            "'metadata', %s)",
            (
                extraction_id,
                self.doc_runs[doc_id],
                doc_id,
                field_path,
                value_raw,
                json.dumps(value_raw),
                detail,
            ),
        )
        return extraction_id

    def citation(
        self,
        extraction_id: UUID,
        doc_id: str,
        page: int,
        bbox: tuple[float, float, float, float],
    ) -> None:
        self._exec(
            "INSERT INTO extract.citations (citation_id, extraction_id, doc_id, page_num, "
            "bbox_norm, token_ids, source_quote, match_method, match_score) "
            "VALUES (%s, %s, %s, %s, %s::real[], '{}', 'q', 'exact', 1.0)",
            (uuid4(), extraction_id, doc_id, page, list(bbox)),
        )

    def review(
        self,
        doc_id: str,
        field_path: str,
        reason: str = "TOKEN_MISMATCH",
        detail: str = "secret detail",
    ) -> None:
        self._exec(
            "INSERT INTO extract.review_queue (review_id, doc_run_id, doc_id, schema_version, "
            "field_path, proposed_value, reason_code, reason_detail) "
            "VALUES (%s, %s, %s, 'v1', %s, %s::jsonb, %s, %s)",
            (
                uuid4(),
                self.doc_runs[doc_id],
                doc_id,
                field_path,
                json.dumps("raw-proposed"),
                reason,
                detail,
            ),
        )

    def sync_status(self) -> UUID:
        run_id = uuid4()
        self._exec(
            "INSERT INTO registry_sync.sync_status (run_id, source, status, started_at, "
            "finished_at, entities_requested, entities_succeeded, entities_skipped_unchanged, "
            "entities_failed, facts_upserted, requests_made, rate_limit_429_count, "
            "config_snapshot) VALUES (%s, 'all', 'completed', now(), now(), 1, 1, 0, 0, 0, 0, 0, "
            "'{}'::jsonb)",
            (run_id,),
        )
        self._exec(
            "INSERT INTO registry_sync.companies (source, external_id, legal_name, "
            "normalized_name, jurisdiction, status, source_url, raw_hash, synced_at, last_run_id) "
            "VALUES ('sec_edgar', %s, 'Acme', 'acme', 'US', 'active', 'https://x', %s, now(), %s)",
            (str(run_id)[:10], "0" * 64, run_id),
        )
        return run_id

    def batch(
        self,
        *,
        loaded: int = 2,
        quarantined: int = 1,
        header_loaded: int | None = None,
        source_rows: int | None = None,
        verified: bool = True,
        status: str = "completed",
    ) -> UUID:
        batch_id = uuid4()
        total = source_rows if source_rows is not None else loaded + quarantined
        header = loaded if header_loaded is None else header_loaded
        self._exec(
            "INSERT INTO clean_reconcile.batches (batch_id, run_id, source_uri, source_format, "
            "source_sha256, schema_version, source_rows, loaded_rows, quarantined_rows, "
            "conservation_verified, status, finished_at) "
            "VALUES (%s, %s, 'file', 'csv', %s, 'v1', %s, %s, %s, %s, %s, now())",
            (batch_id, uuid4(), "1" * 64, total, header, quarantined, verified, status),
        )
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            company_id = conn.execute("SELECT id FROM registry_sync.companies LIMIT 1").fetchone()
            for row_num in range(1, loaded + 1):
                assert company_id is not None
                conn.execute(
                    "INSERT INTO clean_reconcile.loaded_records (record_id, batch_id, "
                    "source_row_num, raw_company_name, matched_company_id, match_method, "
                    "amount_minor_units, currency, txn_date, source_pointer) "
                    "VALUES (%s, %s, %s, 'Acme', %s, 'exact', 100, 'USD', '2026-01-01', 'p')",
                    (uuid4(), batch_id, row_num, company_id[0]),
                )
            for offset in range(quarantined):
                conn.execute(
                    "INSERT INTO clean_reconcile.quarantined_records (quarantine_id, batch_id, "
                    "source_row_num, reason_code, reason_detail, raw_payload) "
                    "VALUES (%s, %s, %s, 'BAD_DATE', 'x', %s::jsonb)",
                    (
                        uuid4(),
                        batch_id,
                        loaded + offset + 1,
                        json.dumps({"name": "Private Person"}),
                    ),
                )
        return batch_id

    def bench_run(
        self,
        runner: str = "claude",
        accuracies: tuple[float, ...] = (1.0, 0.5),
        run_status: str = "completed",
    ) -> None:
        run_id = uuid4()
        self._exec(
            "INSERT INTO mcp_bench.bench_runs (run_id, run_key, golden_set_id, runner_name, "
            "client_version, model_id, billing_mode, status, config_hash) "
            "VALUES (%s, %s, 'golden', %s, '1.0.0', 'model-x', 'subscription', %s, 'c')",
            (run_id, str(run_id), runner, run_status),
        )
        for index, accuracy in enumerate(accuracies):
            status = (
                "refused" if index == len(accuracies) - 1 and len(accuracies) > 1 else "verified"
            )
            self._exec(
                "INSERT INTO mcp_bench.doc_results (result_id, run_id, doc_id, status, "
                "accuracy_score, verified_citation_rate, latency_ms, cost_usd) "
                "VALUES (%s, %s, %s, %s, %s, 1.0, 1000, 0.5)",
                (
                    uuid4(),
                    run_id,
                    hashlib.sha256(f"b{index}".encode()).hexdigest(),
                    status,
                    accuracy,
                ),
            )

    def full_dataset(self) -> str:
        """Two documents, three values, a review item, a conserved batch and a benchmark run."""
        doc = self.document("invoice-a", pages=2)
        self.value(doc, "invoice.total", "1,250.00", page=1, bbox=(0.62, 0.81, 0.78, 0.84))
        self.value(doc, "invoice.number", "INV-7", page=2, bbox=(0.1, 0.05, 0.3, 0.08))
        other = self.document("invoice-b")
        self.value(other, "invoice.total", "99.00")
        self.review(other, "invoice.date")
        self.sync_status()
        self.batch()
        self.bench_run()
        return doc


@pytest.fixture
def report_settings(
    report_test_dsn: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[ReportSettings]:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATABASE_URL", report_test_dsn)
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("DIST_DIR", str(tmp_path / "dist"))
    monkeypatch.setenv("BUILD_DIR", str(tmp_path / "build"))
    monkeypatch.setenv("ENV", "ci")
    monkeypatch.setenv("SITE_BASE_URL", "https://site.example/")
    with psycopg.connect(report_test_dsn, autocommit=True) as conn:
        conn.execute(
            sql.SQL("TRUNCATE {} CASCADE").format(
                sql.SQL(", ").join(sql.SQL(t) for t in UPSTREAM_TABLES)
            )
        )
    yield ReportSettings(
        env="ci",
        database_url=SecretStr(report_test_dsn),
        data_dir=data_dir,
        dist_dir=tmp_path / "dist",
        build_dir=tmp_path / "build",
        site_base_url="https://site.example/",
    )
    close_pools()


@pytest.fixture
def seed(report_settings: ReportSettings, report_test_dsn: str) -> Seeder:
    return Seeder(dsn=report_test_dsn, data_dir=report_settings.data_dir)


@pytest.fixture
def conn(report_settings: ReportSettings) -> Iterator[psycopg.Connection]:  # type: ignore[type-arg]
    with get_connection("report", settings=report_settings) as connection:
        yield connection
