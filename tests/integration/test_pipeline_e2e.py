"""Offline end-to-end run of every service against one fresh Postgres 16 database."""

import hashlib
import io
import json
from collections.abc import Callable
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg
import pytest
import respx
import yaml
from conftest import (
    GOLDEN_DIR,
    LEDGER_DIR,
    RECORDED_DOC_IDS,
    REPO_ROOT,
    mock_network,
)
from e2e_recordings import REGISTRY_COMPANIES_HOUSE, REGISTRY_EDGAR
from openpyxl import load_workbook
from pydantic import ValidationError

from clean_reconcile.__main__ import main as reconcile_main
from extract.__main__ import main as extract_main
from ingest_docs.models import DocumentTruth, SourceItem
from ingest_docs.runner import run_ingest
from mcp_bench.__main__ import main as bench_main
from platform_cli.__main__ import main as platform_main
from registry_sync.__main__ import main as registry_main
from report.__main__ import main as report_main
from sourcetrace_platform.db import close_pools

WATCHLIST_PATH = REPO_ROOT / "services" / "registry-sync" / "config" / "watchlist.yaml"
WORKBOOK_NAME = "portfolio_report.xlsx"
# Sheet and column whose value is the registry sync time of the latest run; it changes per run.
SYNC_TIME_SHEET = "Reconciliation_Audit"
SYNC_TIME_COLUMN = "registry_synced_at"

# Tables holding pipeline results (run ledgers are append-only by design and checked apart).
CONTENT_TABLES = (
    "ingest_docs.documents",
    "extract.document_pages",
    "extract.verified_extractions",
    "extract.citations",
    "extract.review_queue",
    "registry_sync.companies",
    "registry_sync.company_facts",
    "clean_reconcile.batches",
    "clean_reconcile.loaded_records",
    "clean_reconcile.quarantined_records",
    "clean_reconcile.reconciliation_reports",
    "mcp_bench.doc_results",
    "report.publish_runs",
)
RUN_LEDGER_TABLES = (
    "ingest_docs.ingest_runs",
    "extract.extraction_runs",
    "registry_sync.sync_status",
    "mcp_bench.bench_runs",
)
UPSTREAM_VIEW_TABLES = {
    "extract": "report.v_verified_facts",
    "clean_reconcile": "report.v_reconciliation_audit",
    "mcp_bench": "report.v_bench_comparison",
    "review": "report.v_review_queue_summary",
}


@dataclass(slots=True)
class PassResult:
    exit_codes: dict[str, int] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    ledger_counts: dict[str, int] = field(default_factory=dict)
    dist_digest: dict[str, str] = field(default_factory=dict)
    site_data: dict[str, Any] = field(default_factory=dict)
    view_counts: dict[str, int] = field(default_factory=dict)
    publish_key: str = ""
    workbook: bytes = b""


def _watchlist_entities() -> set[tuple[str, str]]:
    payload = yaml.safe_load(WATCHLIST_PATH.read_text(encoding="utf-8"))
    return {(entry["source"], entry["external_id"]) for entry in payload["entities"]}


def _golden_items() -> tuple[SourceItem, ...]:
    manifest = json.loads((GOLDEN_DIR / "manifest.json").read_text(encoding="utf-8"))
    items: list[SourceItem] = []
    for entry in manifest["documents"]:
        if entry["doc_id"] not in RECORDED_DOC_IDS:
            continue
        path = REPO_ROOT / entry["file_path"]
        truth_text = (REPO_ROOT / entry["ground_truth_path"]).read_text(encoding="utf-8")
        try:
            truth: DocumentTruth | None = DocumentTruth.model_validate_json(truth_text)
        except ValidationError:
            truth = None
        items.append(
            SourceItem(
                doc_type=entry["doc_type"],
                mime_type=entry["mime_type"],
                raw_bytes=path.read_bytes(),
                source_uri=f"fixture://golden_bench/{path.name}",
                filename=path.name,
                locale_hint=entry["locale_hint"],
                relative_dir=f"golden/{manifest['golden_set_id']}",
                truth=truth,
            )
        )
    assert len(items) == len(RECORDED_DOC_IDS)
    return tuple(items)


def _cli(label: str, main: Callable[[list[str]], int], argv: list[str], out: PassResult) -> None:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = main(argv)
    close_pools()
    out.exit_codes[label] = code
    out.outputs[label] = buffer.getvalue()


def _count(conn: psycopg.Connection[Any], table: str) -> int:
    row = conn.execute(f"SELECT count(*) FROM {table}").fetchone()
    assert row is not None
    return int(row[0])


def _dist_digest(dist: Path) -> dict[str, str]:
    return {
        path.relative_to(dist).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(dist.rglob("*"))
        if path.is_file()
    }


def run_full_pipeline(root: Path, dsn: str) -> PassResult:
    out = PassResult()
    _cli("migrate", platform_main, ["migrate"], out)

    ingest = run_ingest("synthetic", synthetic_count=0, extra_items=_golden_items())
    close_pools()
    out.exit_codes["ingest"] = 1 if ingest.status == "failed" else 0
    out.outputs["ingest"] = json.dumps(
        {
            "status": ingest.status,
            "docs_attempted": ingest.docs_attempted,
            "docs_ingested": ingest.docs_ingested,
            "docs_skipped_duplicate": ingest.docs_skipped_duplicate,
            "docs_failed": ingest.docs_failed,
        }
    )

    with respx.mock(assert_all_called=False) as mock:
        mock_network(mock)
        _cli("extract", extract_main, ["run", "--latest"], out)
        _cli("registry", registry_main, ["sync", "--strict"], out)
        _cli(
            "reconcile",
            reconcile_main,
            ["run", "--input", str(LEDGER_DIR / "sample.csv"), "--format", "csv"],
            out,
        )

    _cli(
        "bench",
        bench_main,
        [
            "run",
            "--offline",
            "--manifest",
            str(GOLDEN_DIR / "manifest.json"),
            "--runners",
            "claude_cli",
            "--doc-ids",
            *RECORDED_DOC_IDS,
        ],
        out,
    )
    _cli("report", report_main, ["build", "--skip-sheets"], out)

    with psycopg.connect(dsn) as conn:
        for table in CONTENT_TABLES:
            out.counts[table] = _count(conn, table)
        for table in RUN_LEDGER_TABLES:
            out.ledger_counts[table] = _count(conn, table)
        for label, view in UPSTREAM_VIEW_TABLES.items():
            out.view_counts[label] = _count(conn, view)
        row = conn.execute(
            "SELECT publish_key FROM report.publish_runs ORDER BY published_at DESC LIMIT 1"
        ).fetchone()
        out.publish_key = str(row[0]) if row else ""

    dist = root / "dist"
    out.dist_digest = _dist_digest(dist)
    out.workbook = (dist / WORKBOOK_NAME).read_bytes()
    data_dir = dist / "site" / "data"
    for path in sorted(data_dir.glob("*.json")):
        out.site_data[path.name] = json.loads(path.read_text(encoding="utf-8"))
    return out


@pytest.fixture(scope="module")
def runs(e2e_env: Path, e2e_dsn: str) -> tuple[PassResult, PassResult]:
    first = run_full_pipeline(e2e_env, e2e_dsn)
    second = run_full_pipeline(e2e_env, e2e_dsn)
    return first, second


def _json_out(result: PassResult, label: str) -> dict[str, Any]:
    payload = json.loads(result.outputs[label])
    assert isinstance(payload, dict)
    return payload


def _query(dsn: str, query: str, params: tuple[object, ...] = ()) -> list[tuple[Any, ...]]:
    with psycopg.connect(dsn) as conn:
        return conn.execute(query, params).fetchall()


def test_every_stage_exits_cleanly(runs: tuple[PassResult, PassResult]) -> None:
    for result in runs:
        assert set(result.exit_codes) == {
            "migrate",
            "ingest",
            "extract",
            "registry",
            "reconcile",
            "bench",
            "report",
        }
        assert all(code == 0 for code in result.exit_codes.values()), result.exit_codes
        assert _json_out(result, "report")["status"] == "published"


def test_ingest_stored_every_golden_document_once(
    runs: tuple[PassResult, PassResult], e2e_dsn: str
) -> None:
    first, second = runs
    assert _json_out(first, "ingest")["docs_ingested"] == len(RECORDED_DOC_IDS)
    assert _json_out(second, "ingest")["docs_ingested"] == 0
    assert _json_out(second, "ingest")["docs_skipped_duplicate"] == len(RECORDED_DOC_IDS)
    doc_ids = {
        row[0].strip() for row in _query(e2e_dsn, "SELECT doc_id FROM ingest_docs.documents")
    }
    assert doc_ids == set(RECORDED_DOC_IDS)


def test_every_published_value_has_a_citation_and_a_bbox(
    runs: tuple[PassResult, PassResult],
) -> None:
    for result in runs:
        values = result.site_data["values.json"]
        citations = {c["citation_id"]: c for c in result.site_data["citations.json"]}
        documents = {d["doc_id"]: d for d in result.site_data["documents.json"]}
        assert values, "the site published no values"
        for value in values:
            citation = citations.get(value["citation_id"])
            assert citation is not None, f"{value['value_id']} has no citation"
            assert citation["value_id"] == value["value_id"]
            assert citation["doc_id"] == value["doc_id"]
            x0, y0, x1, y1 = citation["bbox_norm"]
            assert 0.0 <= x0 < x1 <= 1.0
            assert 0.0 <= y0 < y1 <= 1.0
            assert citation["page_num"] == value["page_num"] >= 1
            assert citation["match_method"]
            pages = {p["page_num"]: p for p in documents[value["doc_id"]]["pages"]}
            assert value["page_num"] in pages
            assert pages[value["page_num"]]["image"]
        assert len(citations) == len(values)
        for path in (p for p in result.dist_digest if p.endswith(".webp")):
            assert result.dist_digest[path]


def test_row_counts_flow_from_documents_to_verified_and_review(
    runs: tuple[PassResult, PassResult], e2e_dsn: str
) -> None:
    from extract.doc_types import get_doc_type

    first, _ = runs
    summary = _json_out(first, "extract")
    assert summary["docs_attempted"] == len(RECORDED_DOC_IDS)
    assert summary["total_fields"] == summary["verified_fields"] + summary["review_fields"]

    per_doc = _query(
        e2e_dsn,
        """
        SELECT d.doc_id, d.doc_type, d.page_count,
               (SELECT count(*) FROM extract.verified_extractions v WHERE v.doc_id = d.doc_id),
               (SELECT count(*) FROM extract.review_queue r
                  WHERE r.doc_id = d.doc_id
                    AND NOT EXISTS (SELECT 1 FROM extract.verified_extractions v
                                    WHERE v.doc_id = r.doc_id AND v.field_path = r.field_path)),
               (SELECT count(*) FROM extract.document_pages p WHERE p.doc_id = d.doc_id)
        FROM ingest_docs.documents d
        """,
    )
    assert len(per_doc) == len(RECORDED_DOC_IDS)
    for _doc_id, doc_type, page_count, verified, review, pages in per_doc:
        assert verified + review == len(get_doc_type(doc_type).fields)
        assert pages == page_count
    assert sum(row[3] for row in per_doc) == summary["verified_fields"]
    assert sum(row[4] for row in per_doc) == summary["review_fields"]

    counts = first.counts
    assert counts["extract.verified_extractions"] == summary["verified_fields"]
    assert counts["extract.citations"] == counts["extract.verified_extractions"]
    assert counts["extract.review_queue"] == summary["review_fields"]
    assert counts["mcp_bench.doc_results"] == len(RECORDED_DOC_IDS)

    site = first.site_data
    assert len(site["documents.json"]) == counts["ingest_docs.documents"]
    assert len(site["values.json"]) == counts["extract.verified_extractions"]
    assert len(site["citations.json"]) == counts["extract.citations"]
    metrics = site["metrics.json"]
    assert metrics["documents"] == counts["ingest_docs.documents"]
    assert metrics["citations"] == counts["extract.citations"]
    assert metrics["bbox_coverage"] == 1.0
    extract_review = sum(
        row["item_count"] for row in metrics["review_queue"] if row["source_service"] == "extract"
    )
    assert extract_review == counts["extract.review_queue"]


def test_reconciliation_conserves_every_source_row(
    runs: tuple[PassResult, PassResult], e2e_dsn: str
) -> None:
    first, second = runs
    for result in (first, second):
        proof = _json_out(result, "reconcile")
        assert proof["conservation_verified"] is True
        assert proof["loaded_rows"] > 0
        assert proof["source_rows"] == proof["loaded_rows"] + proof["quarantined_rows"]
        assert sum(proof["quarantine_by_reason"].values()) == proof["quarantined_rows"]
        assert sum(proof["match_breakdown"].values()) == proof["loaded_rows"]
    assert _json_out(first, "reconcile")["batch_id"] == _json_out(second, "reconcile")["batch_id"]

    ((source, loaded, quarantined, verified),) = _query(
        e2e_dsn,
        "SELECT source_rows, loaded_rows, quarantined_rows, conservation_verified "
        "FROM clean_reconcile.batches",
    )
    assert verified is True
    actual_loaded = _query(e2e_dsn, "SELECT count(*) FROM clean_reconcile.loaded_records")[0][0]
    actual_quarantined = _query(
        e2e_dsn, "SELECT count(*) FROM clean_reconcile.quarantined_records"
    )[0][0]
    assert (loaded, quarantined) == (actual_loaded, actual_quarantined)
    assert source == actual_loaded + actual_quarantined

    ledger_rows = len((LEDGER_DIR / "sample.csv").read_text(encoding="utf-8-sig").splitlines()) - 1
    assert source == ledger_rows
    metrics = second.site_data["metrics.json"]
    assert metrics["reconciliation_batches"] == metrics["reconciliation_conserved"] == 1
    assert metrics["reconciliation_source_rows"] == source
    clean_review = sum(
        row["item_count"]
        for row in metrics["review_queue"]
        if row["source_service"] == "clean_reconcile"
    )
    assert clean_review == quarantined


def test_reconciled_records_point_at_synced_registry_entities(e2e_dsn: str, runs: object) -> None:
    del runs
    mocked = {("sec_edgar", cik) for cik, _ in REGISTRY_EDGAR} | {
        ("companies_house", number) for number, _ in REGISTRY_COMPANIES_HOUSE
    }
    assert mocked == _watchlist_entities()
    synced_rows = _query(e2e_dsn, "SELECT source, external_id FROM registry_sync.companies")
    assert set(synced_rows) == mocked
    matched = {
        row[0]
        for row in _query(
            e2e_dsn,
            "SELECT DISTINCT c.legal_name FROM clean_reconcile.loaded_records l "
            "JOIN registry_sync.companies c ON c.id = l.matched_company_id",
        )
    }
    assert matched
    assert matched <= {name for _, name in REGISTRY_EDGAR} | {
        name for _, name in REGISTRY_COMPANIES_HOUSE
    }
    loaded = _query(e2e_dsn, "SELECT count(*) FROM clean_reconcile.loaded_records")[0][0]
    joined = _query(
        e2e_dsn,
        "SELECT count(*) FROM clean_reconcile.loaded_records l "
        "JOIN registry_sync.companies c ON c.id = l.matched_company_id",
    )[0][0]
    assert joined == loaded


def test_report_views_return_rows_for_every_upstream_service(
    runs: tuple[PassResult, PassResult], e2e_dsn: str
) -> None:
    from report.repository import load_report_data

    with psycopg.connect(e2e_dsn) as conn:
        data = load_report_data(conn)
    assert len(data.facts) == runs[0].counts["extract.verified_extractions"]
    assert all(fact.citation_id and fact.bbox_norm for fact in data.facts)
    assert len(data.recon) == 1
    assert data.recon[0].registry_sync_status == "completed"
    assert data.recon[0].registry_synced_at is not None
    assert len(data.bench) == 1
    assert data.bench[0].docs_total == len(RECORDED_DOC_IDS)
    assert {row.source_service for row in data.reviews} == {"extract", "clean_reconcile"}
    for label, count in runs[1].view_counts.items():
        assert count > 0, f"report view for {label} is empty"


def test_second_full_run_is_idempotent_for_pipeline_tables(
    runs: tuple[PassResult, PassResult],
) -> None:
    first, second = runs
    stable = {t: n for t, n in first.counts.items() if t != "report.publish_runs"}
    assert {t: n for t, n in second.counts.items() if t != "report.publish_runs"} == stable
    assert (
        second.ledger_counts["mcp_bench.bench_runs"] == first.ledger_counts["mcp_bench.bench_runs"]
    )
    for table in ("ingest_docs.ingest_runs", "registry_sync.sync_status"):
        assert second.ledger_counts[table] == first.ledger_counts[table] + 1
    assert _json_out(second, "registry")["entities_skipped_unchanged"] == len(_watchlist_entities())
    assert _json_out(second, "registry")["facts_upserted"] == 0
    # Documents completed on the first pass are skipped before any LLM call; the partial one is
    # retried, so only it can contribute new verified fields.
    first_extract = _json_out(first, "extract")
    second_extract = _json_out(second, "extract")
    assert second_extract["docs_skipped"] == first_extract["docs_succeeded"]
    assert (
        second_extract["docs_attempted"]
        == first_extract["docs_attempted"] - first_extract["docs_succeeded"]
    )
    assert second_extract["verified_fields"] <= first_extract["verified_fields"]


def test_second_run_dist_matches_except_for_regenerated_citation_state(
    runs: tuple[PassResult, PassResult],
) -> None:
    first, second = runs
    volatile = {
        "portfolio_report.xlsx",
        "site/data/values.json",
        "site/data/citations.json",
        "site/data/metrics.json",
    }
    assert set(first.dist_digest) == set(second.dist_digest)
    differing = {p for p in first.dist_digest if first.dist_digest[p] != second.dist_digest[p]}
    assert differing <= volatile


def _sheet_cells(data: bytes) -> dict[str, list[list[object]]]:
    workbook = load_workbook(io.BytesIO(data))
    return {
        sheet.title: [[cell.value for cell in row] for row in sheet.iter_rows()]
        for sheet in workbook.worksheets
    }


def test_second_run_site_is_byte_identical_and_workbook_differs_only_in_sync_time(
    runs: tuple[PassResult, PassResult],
) -> None:
    first, second = runs
    site_first = {p: d for p, d in first.dist_digest.items() if p.startswith("site/")}
    site_second = {p: d for p, d in second.dist_digest.items() if p.startswith("site/")}
    assert site_first
    assert site_first == site_second

    cells_first = _sheet_cells(first.workbook)
    cells_second = _sheet_cells(second.workbook)
    assert cells_first.keys() == cells_second.keys()
    assert SYNC_TIME_COLUMN in cells_first[SYNC_TIME_SHEET][0]
    for sheet, rows_first in cells_first.items():
        rows_second = cells_second[sheet]
        assert len(rows_first) == len(rows_second), sheet
        for row_idx, (row_a, row_b) in enumerate(zip(rows_first, rows_second, strict=True)):
            assert len(row_a) == len(row_b), (sheet, row_idx)
            for col_idx, (value_a, value_b) in enumerate(zip(row_a, row_b, strict=True)):
                if value_a == value_b:
                    continue
                header = rows_first[0][col_idx]
                is_sync_time = (
                    sheet == SYNC_TIME_SHEET and header == SYNC_TIME_COLUMN and row_idx > 0
                )
                assert is_sync_time, (sheet, row_idx, header, value_a, value_b)


def test_rebuilding_report_on_same_state_is_byte_identical_with_stable_publish_key(
    runs: tuple[PassResult, PassResult],
    e2e_env: Path,
) -> None:
    del runs  # the pipeline runs must have populated the database first
    dist = e2e_env / "dist"
    rebuilds: list[tuple[str, dict[str, str]]] = []
    for label in ("rebuild_a", "rebuild_b"):
        result = PassResult()
        _cli("report", report_main, ["build", "--skip-sheets"], result)
        assert result.exit_codes["report"] == 0, label
        assert _json_out(result, "report")["status"] == "published"
        rebuilds.append((_json_out(result, "report")["publish_key"], _dist_digest(dist)))
    (key_a, digest_a), (key_b, digest_b) = rebuilds
    assert digest_a[WORKBOOK_NAME] == digest_b[WORKBOOK_NAME]
    assert digest_a == digest_b
    assert key_a == key_b
