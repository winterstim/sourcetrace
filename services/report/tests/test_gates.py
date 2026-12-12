import json
from datetime import UTC, datetime
from pathlib import Path

import psycopg
import pytest
from conftest import Seeder

from report.build import build_report
from report.build_files import swap_directory
from report.config import ReportSettings
from report.excel import write_workbook
from report.gates import (
    GateError,
    ScanPolicy,
    check_data,
    check_internal_links,
    check_site_base_url,
    check_size,
    scan_sheets,
    scan_site,
    scan_workbook,
)
from report.models import Fact, ReconRow, ReportData
from report.tables import Sheet

POLICY = ScanPolicy(secrets=("very-private-value",))


def _gates(exc: pytest.ExceptionInfo[GateError]) -> set[str]:
    return {failure.gate for failure in exc.value.failures}


def _fact(**overrides: object) -> Fact:
    base: dict[str, object] = {
        "extraction_id": "e",
        "doc_id": "d" * 64,
        "doc_type": "t",
        "field_path": "f",
        "value_raw": "v",
        "value_normalized": "v",
        "currency": None,
        "citation_id": "c",
        "page_num": 1,
        "bbox_norm": (0.1, 0.1, 0.2, 0.2),
        "match_method": "exact",
        "match_score": 1.0,
        "image_path": None,
        "verified_at": datetime(2026, 1, 1, tzinfo=UTC),
    }
    base.update(overrides)
    return Fact(**base)  # type: ignore[arg-type]


def _recon(**overrides: object) -> ReconRow:
    base: dict[str, object] = {
        "batch_id": "b" * 36,
        "source_format": "csv",
        "source_rows": 3,
        "loaded_rows": 2,
        "quarantined_rows": 1,
        "loaded_actual": 2,
        "quarantined_actual": 1,
        "conservation_verified": True,
        "status": "completed",
        "registry_sync_status": None,
        "registry_synced_at": None,
    }
    base.update(overrides)
    return ReconRow(**base)  # type: ignore[arg-type]


def test_clean_data_passes_all_data_gates() -> None:
    assert check_data(ReportData(facts=[_fact()], recon=[_recon()])) == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"page_num": None},
        {"page_num": 0},
        {"bbox_norm": None},
        {"bbox_norm": (0.5, 0.5, 0.4, 0.6)},
        {"bbox_norm": (0.0, 0.0, 1.2, 0.5)},
    ],
)
def test_incomplete_citation_fails_coverage(overrides: dict[str, object]) -> None:
    failures = check_data(ReportData(facts=[_fact(**overrides)]))
    assert [f.gate for f in failures] == ["bbox_coverage"]


def test_missing_citation_is_unverified() -> None:
    failures = check_data(ReportData(facts=[_fact(citation_id=None, match_method=None)]))
    assert [f.gate for f in failures] == ["unverified_value"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"loaded_rows": 1},
        {"conservation_verified": False},
        {"loaded_actual": 1},
        {"quarantined_actual": 5},
    ],
)
def test_broken_conservation_fails(overrides: dict[str, object]) -> None:
    failures = check_data(ReportData(recon=[_recon(**overrides)]), min_verified_values=0)
    assert [f.gate for f in failures] == ["conservation"]


@pytest.mark.parametrize("status", ["running", "failed", "partial"])
def test_only_completed_batches_are_gated(status: str) -> None:
    assert (
        check_data(ReportData(recon=[_recon(status=status, loaded_rows=0)]), min_verified_values=0)
        == []
    )


def test_size_gate_boundary() -> None:
    assert check_size(99, 100) == []
    assert [f.gate for f in check_size(100, 100)] == ["bundle_size"]


@pytest.mark.parametrize(
    "text",
    [
        "-----BEGIN PRIVATE KEY-----\nabc",
        '{"type": "service_account"}',
        "postgres://user:hunter2@host/db",
        "AIzaSyA1234567890abcdefghijklmnop",
        "sk-abcdefghijklmnopqrstuvwxyz",
        "ghp_abcdefghijklmnopqrstuvwxyz0123",
        "Authorization: Bearer abcdefghijklmnopqrstuvwxyz",
    ],
)
def test_secret_patterns_are_detected_in_site_files(tmp_path: Path, text: str) -> None:
    (tmp_path / "page.html").write_text(f"<p>{text}</p>")
    failures = scan_site(tmp_path, ScanPolicy())
    assert [f.gate for f in failures] == ["secret_scan"]
    assert text not in failures[0].detail


def test_configured_secret_value_is_detected_everywhere(tmp_path: Path) -> None:
    (tmp_path / "data.json").write_text('["very-private-value"]')
    assert scan_site(tmp_path, POLICY)
    write_workbook([Sheet("S", ("h",), [["x very-private-value"]])], tmp_path / "w.xlsx")
    assert scan_workbook(tmp_path / "w.xlsx", POLICY)
    assert scan_sheets([Sheet("S", ("h",), [["very-private-value"]])], POLICY)


def test_the_example_api_request_does_not_trip_the_scan(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    seed.full_dataset()
    build_report(report_settings, target="html")
    assert scan_site(report_settings.dist_dir / "site", ScanPolicy()) == []


def test_injected_unverified_row_fails_before_dist_is_touched(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.full_dataset()
    build_report(report_settings, skip_sheets=True)
    marker = report_settings.dist_dir / "site" / "marker-from-good-build"
    marker.write_text("keep")
    seed.value(doc, "invoice.sneaky", "666", cited=False)
    with pytest.raises(GateError) as caught:
        build_report(report_settings, skip_sheets=True)
    assert {f.gate for f in caught.value.failures} == {"unverified_value"}
    assert marker.read_text() == "keep"


def test_field_in_both_verified_and_review_queue_fails(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("a")
    seed.value(doc, "invoice.total", "5")
    seed.review(doc, "invoice.total")
    with pytest.raises(GateError) as caught:
        build_report(report_settings, skip_sheets=True)
    assert "unverified_value" in {f.gate for f in caught.value.failures}


def test_missing_page_image_fails_and_keeps_dist(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("a", with_png=False)
    seed.value(doc, "invoice.total", "5")
    with pytest.raises(GateError) as caught:
        build_report(report_settings, skip_sheets=True)
    assert {f.gate for f in caught.value.failures} == {"bbox_coverage", "internal_links"}
    assert any("missing page image" in f.detail for f in caught.value.failures)
    assert not (report_settings.dist_dir / "site").exists()


def test_oversized_bundle_fails(report_settings: ReportSettings, seed: Seeder) -> None:
    seed.full_dataset()
    tiny = report_settings.model_copy(update={"max_bundle_bytes": 1000})
    with pytest.raises(GateError) as caught:
        build_report(tiny, skip_sheets=True)
    assert "bundle_size" in {f.gate for f in caught.value.failures}
    assert not (tiny.dist_dir / "site").exists()


def test_secret_in_a_value_fails_and_is_never_published(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("a")
    seed.value(doc, "invoice.note", "postgres://admin:s3cretpw@db.example/prod")
    with pytest.raises(GateError) as caught:
        build_report(report_settings, skip_sheets=True)
    assert "secret_scan" in {f.gate for f in caught.value.failures}
    assert not report_settings.dist_dir.exists() or not any(report_settings.dist_dir.rglob("*"))


def test_broken_conservation_in_database_fails(
    report_settings: ReportSettings, seed: Seeder, report_test_dsn: str
) -> None:
    seed.full_dataset()
    with psycopg.connect(report_test_dsn, autocommit=True) as conn:
        conn.execute("UPDATE clean_reconcile.batches SET loaded_rows = loaded_rows + 1")
    with pytest.raises(GateError) as caught:
        build_report(report_settings, skip_sheets=True)
    assert {f.gate for f in caught.value.failures} == {"conservation"}


def test_failed_build_leaves_no_partial_dist_and_marks_run_failed(
    report_settings: ReportSettings, seed: Seeder, conn: psycopg.Connection
) -> None:
    doc = seed.document("a")
    seed.value(doc, "invoice.total", "1", cited=False)
    with pytest.raises(GateError):
        build_report(report_settings, skip_sheets=True)
    status = conn.execute(
        "SELECT status FROM platform.pipeline_runs WHERE service_name = 'report'"
    ).fetchone()
    assert status == ("failed",)
    assert conn.execute("SELECT COUNT(*) FROM report.publish_runs").fetchone() == (0,)


def test_swap_directory_replaces_content_atomically(tmp_path: Path) -> None:
    live = tmp_path / "dist" / "site"
    live.mkdir(parents=True)
    (live / "old.txt").write_text("old")
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "new.txt").write_text("new")
    swap_directory(staged, live)
    assert [p.name for p in live.iterdir()] == ["new.txt"]
    assert sorted(p.name for p in (tmp_path / "dist").iterdir()) == ["site"]
    assert json.dumps(1)


def test_failed_and_partial_batches_do_not_block_but_are_listed(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    seed.sync_status()
    seed.batch()
    bad = seed.batch(loaded=1, quarantined=1, header_loaded=0, status="partial")
    build_report(report_settings.model_copy(update={"min_verified_values": 0}), skip_sheets=True)
    metrics = json.loads((report_settings.dist_dir / "site/data/metrics.json").read_text())
    assert metrics["reconciliation_batches"] == 1
    assert [b["batch_id"] for b in metrics["reconciliation_unchecked"]] == [str(bad)]
    from openpyxl import load_workbook

    audit = load_workbook(report_settings.dist_dir / "portfolio_report.xlsx")[
        "Reconciliation_Audit"
    ]
    assert {audit.cell(row=r, column=7).value for r in (2, 3)} == {"completed", "partial"}


def test_a_completed_broken_batch_still_blocks(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    seed.sync_status()
    seed.batch(loaded=1, quarantined=1, header_loaded=0, status="completed")
    with pytest.raises(GateError):
        build_report(report_settings, skip_sheets=True)


def test_empty_site_base_url_fails_on_publishing_runs_only() -> None:
    assert [f.gate for f in check_site_base_url("prod", " ")] == ["site_base_url"]
    assert [f.gate for f in check_site_base_url("ci", "")] == ["site_base_url"]
    assert check_site_base_url("local", "") == []
    assert check_site_base_url("prod", "https://x.example/") == []


def test_build_with_empty_base_url_fails_for_excel_but_not_local(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    seed.full_dataset()
    with pytest.raises(GateError) as caught:
        build_report(report_settings.model_copy(update={"site_base_url": ""}), target="excel")
    assert {f.gate for f in caught.value.failures} == {"site_base_url"}
    local = report_settings.model_copy(update={"site_base_url": "", "env": "local"})
    build_report(local, target="excel")


@pytest.mark.parametrize(
    "value",
    ["ada.lovelace@mail.example", "+353 1 234 5678", "DE89 3704 0044 0532 0130 00", "123-45-6789"],
)
def test_pii_is_blocked_in_every_output(
    report_settings: ReportSettings, seed: Seeder, value: str
) -> None:
    doc = seed.document("a")
    seed.value(doc, "party.contact", value)
    with pytest.raises(GateError) as caught:
        build_report(report_settings, skip_sheets=True)
    gates = [f for f in caught.value.failures if f.gate == "pii_scan"]
    assert {f.detail.split(":")[0] for f in gates} >= {
        "data/values.json",
        "portfolio_report.xlsx",
    }
    assert all(value not in f.detail for f in gates)


def test_allowlisted_synthetic_pii_is_published(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("a")
    seed.value(doc, "party.contact", "ada.lovelace@mail.example")
    seed.value(doc, "party.tax_id", "123-45-6789")
    allowed = report_settings.model_copy(update={"scan_allowlist": ("ada.lovelace@mail.example",)})
    with pytest.raises(GateError) as caught:
        build_report(allowed, skip_sheets=True)
    assert all("ssn" in f.detail for f in caught.value.failures)
    both = report_settings.model_copy(
        update={"scan_allowlist": ("ada.lovelace@mail.example", "123-45-6789")}
    )
    build_report(both, skip_sheets=True)


def test_sheets_cells_are_scanned_for_pii() -> None:
    sheet = Sheet("S", ("h",), [["call +353 1 234 5678"]])
    assert [f.gate for f in scan_sheets([sheet], ScanPolicy())] == ["pii_scan"]
    assert scan_sheets([sheet], ScanPolicy(allowlist=frozenset({"+353 1 234 5678"}))) == []


def test_internal_links_gate(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "index.html").write_text(
        '<a href="docs/a.html#x">ok</a><a href="docs/a.html#nope">bad id</a>'
        '<a href="docs/missing.html">bad file</a><a href="https://e.example/">ext</a>'
        '<a href="#top">t</a><p id="top"></p>'
    )
    (tmp_path / "docs" / "a.html").write_text('<p id="x"></p><a href="../index.html#top">b</a>')
    failures = check_internal_links(tmp_path)
    assert sorted(f.detail for f in failures) == [
        "index.html: docs/a.html#nope has no matching id",
        "index.html: docs/missing.html does not exist",
    ]


def test_published_site_has_no_broken_links(report_settings: ReportSettings, seed: Seeder) -> None:
    seed.full_dataset()
    build_report(report_settings, target="html")
    assert check_internal_links(report_settings.dist_dir / "site") == []


def test_core_has_no_document_domain_literals() -> None:
    root = Path(__file__).resolve().parents[1]
    for path in [*(root / "src").rglob("*.py"), *(root / "templates").iterdir()]:
        text = path.read_text()
        for literal in ("synthetic_invoice", "total_amount", "invoice.pdf"):
            assert literal not in text, (path.name, literal)


@pytest.mark.parametrize(
    "text",
    [
        "1 250 000 000",
        "1.234.567.890,12",
        "$1 234 567 890",
        "192.168.100.200",
        'viewBox="0 0 1200 1553"',
        "0 0 1 1",
        "1,250.00",
        "2026-12-10",
        "2026-12-10T20:33:22+00:00",
        "ab" * 32,
        "0001193125-24-012345",
        "image@2x.png",
    ],
)
def test_phone_and_email_patterns_ignore_numeric_noise(text: str, tmp_path: Path) -> None:
    (tmp_path / "page.html").write_text(f"<p>{text}</p>")
    assert scan_site(tmp_path, ScanPolicy()) == []


@pytest.mark.parametrize(
    "text",
    ["+1 415 555 0172", "(415) 555-0172", "555-123-4567", "tel:4155550172", "Phone: 415 555 0172"],
)
def test_phone_formats_with_a_clear_signal_are_blocked(text: str, tmp_path: Path) -> None:
    (tmp_path / "page.html").write_text(f"<p>{text}</p>")
    assert [f.detail.split(": ")[1] for f in scan_site(tmp_path, ScanPolicy())] == [
        "matches phone_number"
    ]


def test_metadata_value_needs_no_citation_but_must_name_its_source() -> None:
    metadata = {
        "citation_id": None,
        "page_num": None,
        "bbox_norm": None,
        "match_method": None,
        "match_score": None,
        "provenance": "metadata",
        "provenance_detail": "SEC EDGAR metadata (form 10-K)",
    }
    assert check_data(ReportData(facts=[_fact(), _fact(extraction_id="m", **metadata)])) == []
    for broken in ({"provenance_detail": None}, {"provenance_detail": " "}, {"citation_id": "c"}):
        failures = check_data(
            ReportData(facts=[_fact(), _fact(extraction_id="m", **{**metadata, **broken})])
        )
        assert [f.gate for f in failures] == ["unverified_value"]


def test_a_document_value_without_citation_still_fails_even_next_to_metadata() -> None:
    failures = check_data(
        ReportData(
            facts=[_fact(citation_id=None, match_method=None, page_num=None, bbox_norm=None)]
        )
    )
    assert [f.gate for f in failures] == ["unverified_value"]
