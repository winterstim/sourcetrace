import hashlib
import json
from pathlib import Path

import psycopg
import pytest
from conftest import Seeder
from pydantic import SecretStr

import report.targets.sheets as sheets_target
from report.__main__ import main
from report.build import build_report
from report.config import ReportSettings
from report.gates import GateError


def _tree(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _failed_gates(exc: GateError) -> set[str]:
    return {failure.gate for failure in exc.failures}


def test_two_consecutive_builds_are_identical(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    seed.full_dataset()
    first = build_report(report_settings, skip_sheets=True)
    snapshot = _tree(report_settings.dist_dir)
    second = build_report(report_settings, skip_sheets=True)
    assert _tree(report_settings.dist_dir) == snapshot
    assert first.publish_key == second.publish_key
    assert (report_settings.dist_dir / "portfolio_report.xlsx").is_file()


def test_publish_runs_records_one_row_per_distinct_publish(
    report_settings: ReportSettings, seed: Seeder, conn: psycopg.Connection
) -> None:
    seed.full_dataset()
    build_report(report_settings, skip_sheets=True)
    build_report(report_settings, skip_sheets=True)
    rows = conn.execute(
        "SELECT targets_status, bundle_bytes, source_watermark FROM report.publish_runs"
    ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == {"html": "published", "excel": "published", "sheets": "skipped"}
    assert rows[0][1] > 0 and rows[0][2] != ""
    metrics = conn.execute(
        "SELECT metrics_json FROM platform.pipeline_runs WHERE service_name = 'report' "
        "ORDER BY started_at DESC LIMIT 1"
    ).fetchone()
    assert metrics is not None
    assert {
        "verified_extraction_count",
        "citation_bbox_coverage",
        "reconciliation_pass_rate",
        "review_queue_backlog",
        "html_bundle_mb",
        "build_duration_ms",
    } <= set(metrics[0])


def test_new_data_changes_the_publish_key(report_settings: ReportSettings, seed: Seeder) -> None:
    doc = seed.full_dataset()
    first = build_report(report_settings, skip_sheets=True)
    seed.value(doc, "invoice.extra", "7")
    assert build_report(report_settings, skip_sheets=True).publish_key != first.publish_key


def test_target_html_writes_only_the_site(report_settings: ReportSettings, seed: Seeder) -> None:
    seed.full_dataset()
    build_report(report_settings, target="html")
    assert (report_settings.dist_dir / "site" / "index.html").is_file()
    assert not (report_settings.dist_dir / "portfolio_report.xlsx").exists()


def test_empty_database_still_builds(report_settings: ReportSettings) -> None:
    empty_ok = report_settings.model_copy(update={"min_verified_values": 0})
    result = build_report(empty_ok, skip_sheets=True)
    assert result.targets["html"] == "published"
    assert (report_settings.dist_dir / "site" / "data" / "values.json").read_text() == "[]\n"
    html = (report_settings.dist_dir / "site" / "index.html").read_text()
    # No facts: no vacuous coverage headline, and the empty tables say so in words.
    assert "values with a highlighted source" not in html
    assert "No documents have been verified yet." in html
    assert "Nothing is waiting for review." in html
    assert 'id="benchmark"' not in html


def test_sheets_target_calls_the_exporter_with_the_env_secret(
    report_settings: ReportSettings, seed: Seeder, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed.full_dataset()
    calls: list[tuple[int, str, str]] = []

    def fake_sync(sheets: list, *, service_account_json: str, sheet_id: str) -> None:  # type: ignore[type-arg]
        calls.append((len(sheets), service_account_json, sheet_id))

    monkeypatch.setattr(sheets_target, "sync_sheets", fake_sync)
    configured = report_settings.model_copy(
        update={"google_service_account_json": SecretStr("sa-json"), "google_sheet_id": "sheet-1"}
    )
    result = build_report(configured, target="sheets")
    assert calls == [(5, "sa-json", "sheet-1")]
    assert result.targets == {"sheets": "published"}
    assert not (configured.dist_dir / "site").exists()


def test_cli_build_succeeds_and_prints_status(
    report_settings: ReportSettings, seed: Seeder, capsys: pytest.CaptureFixture[str]
) -> None:
    seed.full_dataset()
    assert main(["build", "--target", "all", "--skip-sheets"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "published"
    assert payload["targets"]["sheets"] == "skipped"


def test_cli_build_exits_nonzero_on_gate_failure(
    report_settings: ReportSettings, seed: Seeder, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = seed.document("a")
    seed.value(doc, "invoice.total", "1", cited=False)
    assert main(["build", "--skip-sheets"]) == 1
    captured = capsys.readouterr()
    err = json.loads(captured.err[captured.err.index("{\n") :])
    assert err["gate_failures"][0]["gate"] == "unverified_value"
    assert not (report_settings.dist_dir / "site").exists()


def test_registry_lists_every_target_and_selects_by_name() -> None:
    from report.targets import REGISTRY, select

    assert list(REGISTRY) == ["html", "excel", "sheets"]
    assert [t.name for t in select("all")] == ["html", "excel", "sheets"]
    assert [t.name for t in select("excel")] == ["excel"]
