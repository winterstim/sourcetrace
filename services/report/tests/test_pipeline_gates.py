import json
from datetime import UTC, datetime
from pathlib import Path

import psycopg
import pytest
import requests
from conftest import Seeder
from gspread.exceptions import APIError
from pydantic import SecretStr

import report.targets.sheets as sheets_target
from report.__main__ import main
from report.build import build_report
from report.config import ReportSettings
from report.gates import GateError, ScanPolicy, check_data, scan_site
from report.labels import document_title, reason_label, value_caption
from report.models import Fact, ReportData
from sourcetrace_platform.config import collect_secret_values


def _write_manifest(settings: ReportSettings, doc_ids: list[str]) -> None:
    path = settings.manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"documents": [{"doc_id": d} for d in doc_ids]}))


def _gates(exc: GateError) -> set[str]:
    return {f.gate for f in exc.failures}


# --- superseded documents never block publishing -------------------------------------------


def test_superseded_document_with_missing_page_image_does_not_wedge_the_build(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    current = seed.document("current-filing")
    seed.value(current, "total", "10")
    old = seed.document("old-filing", with_png=False)
    seed.value(old, "total", "7")

    with pytest.raises(GateError) as info:  # no manifest: the old fact is still in scope
        build_report(report_settings, target="html")
    assert "bbox_coverage" in _gates(info.value)

    _write_manifest(report_settings, [current])
    build_report(report_settings, target="html")
    values = json.loads((report_settings.dist_dir / "site/data/values.json").read_text())
    assert {v["doc_id"] for v in values} == {current}


def test_documents_in_the_manifest_still_need_their_page_images(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("current-no-png", with_png=False)
    seed.value(doc, "total", "10")
    _write_manifest(report_settings, [doc])
    with pytest.raises(GateError) as info:
        build_report(report_settings, target="html")
    assert "bbox_coverage" in _gates(info.value)


def test_unreadable_manifest_falls_back_to_all_documents(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("a")
    seed.value(doc, "total", "10")
    path = report_settings.manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    build_report(report_settings, target="html")
    assert json.loads((report_settings.dist_dir / "site/data/values.json").read_text())


# --- empty sites are not success -----------------------------------------------------------


def test_empty_database_fails_the_default_gate(report_settings: ReportSettings) -> None:
    with pytest.raises(GateError) as info:
        build_report(report_settings, skip_sheets=True)
    assert _gates(info.value) == {"empty_site"}
    assert not (report_settings.dist_dir / "site").exists()


def test_minimum_verified_values_is_configurable(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("a")
    seed.value(doc, "total", "10")
    build_report(report_settings, target="html")
    strict = report_settings.model_copy(update={"min_verified_values": 2})
    with pytest.raises(GateError) as info:
        build_report(strict, target="html")
    assert _gates(info.value) == {"empty_site"}
    assert check_data(ReportData(), min_verified_values=0) == []


# --- public copy ---------------------------------------------------------------------------


def _fact(path: str, value: str, doc_type: str = "sec_filing") -> Fact:
    return Fact(
        "e" + path,
        "d" * 64,
        doc_type,
        path,
        value,
        value,
        None,
        "c",
        1,
        (0.1, 0.1, 0.2, 0.2),
        "exact",
        1.0,
        None,
        datetime.now(UTC),
    )


def test_titles_and_captions_use_company_period_and_scale() -> None:
    facts = [_fact("company_name", "Meridian Corp."), _fact("filing_date", "2026-02-24")]
    title = document_title("sec_filing", "d" * 64, facts)
    assert title == "Meridian Corp. - SEC filing, filed 2026-02-24"
    assert document_title("sec_filing", "ab" * 32, []) == "SEC filing abababab"
    caption = value_caption(
        title, "total_revenue", "$1,000", "USD", {"scale_factor": 1000, "currency": "USD"}
    )
    assert caption == (
        "Meridian Corp. - SEC filing, filed 2026-02-24 - Total revenue: $1,000 "
        "(USD, table scale x1,000)"
    )


def test_reason_codes_are_plain_words() -> None:
    assert reason_label("TOKEN_MISMATCH").startswith("The cited words")
    assert reason_label("SOMETHING_NEW") == "Something new"


def test_site_copy_is_honest_and_labelled(report_settings: ReportSettings, seed: Seeder) -> None:
    seed.full_dataset()
    build_report(report_settings, target="html")
    html = (report_settings.dist_dir / "site/index.html").read_text()
    assert "proves every number" not in html
    assert (
        "Where the exact number can be boxed it is highlighted, otherwise its whole line is."
        in html
    )
    assert "Sketch: a possible API and webhook (not built yet)" in html
    assert "No hosted API or webhook is available yet" in html
    assert "TOKEN_MISMATCH" not in html
    assert "The cited words were not found" in html
    assert "Document extraction" in html


def test_failed_benchmark_runs_are_not_shown(report_settings: ReportSettings, seed: Seeder) -> None:
    doc = seed.document("a")
    seed.value(doc, "total", "10")
    seed.bench_run(runner="good-runner")
    seed.bench_run(runner="broken-runner", run_status="failed")
    build_report(report_settings, target="html")
    bench = json.loads((report_settings.dist_dir / "site/data/benchmark.json").read_text())
    assert [row["runner_name"] for row in bench] == ["good-runner"]


# --- SEC user agent is a secret ------------------------------------------------------------


def test_sec_user_agent_is_collected_and_scanned(
    report_settings: ReportSettings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SEC_USER_AGENT", "Jane Roe contact-ops.example")
    settings = ReportSettings()
    assert isinstance(settings.sec_user_agent, SecretStr)
    secrets = collect_secret_values(settings)
    assert "Jane Roe contact-ops.example" in secrets
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("<p>agent Jane Roe contact-ops.example</p>")
    failures = scan_site(site, ScanPolicy(secrets=secrets))
    assert [f.gate for f in failures] == ["secret_scan"]


# --- Google Sheets failures ----------------------------------------------------------------


def _api_error() -> APIError:
    response = requests.Response()
    response.status_code = 403
    response._content = b'{"error": {"code": 403, "message": "denied", "status": "PERMISSION"}}'
    return APIError(response)


def test_cli_reports_a_sheets_api_error_cleanly(
    report_settings: ReportSettings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def boom(*_: object, **__: object) -> None:
        raise _api_error()

    monkeypatch.setattr("report.__main__.build_report", boom)
    assert main(["build"]) == 1
    err = json.loads(capsys.readouterr().err)
    assert err["error"] == "GoogleSheetsApiError"
    assert "403" in err["detail"]
    assert "denied" not in json.dumps(err)


def test_sheets_failure_comes_last_and_is_recorded(
    report_settings: ReportSettings, seed: Seeder, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed.full_dataset()

    def boom(*_: object, **__: object) -> None:
        raise _api_error()

    monkeypatch.setattr(sheets_target, "sync_sheets", boom)
    configured = report_settings.model_copy(
        update={
            "google_service_account_json": SecretStr("fake-service-account-material"),
            "google_sheet_id": "sheet-xyz",
        }
    )
    with pytest.raises(APIError):
        build_report(configured, target="all")
    assert (configured.dist_dir / "site/index.html").is_file()  # site and workbook went first
    assert (configured.dist_dir / "portfolio_report.xlsx").is_file()
    with psycopg.connect(str(configured.database_url.get_secret_value())) as conn:
        row = conn.execute("SELECT targets_status FROM report.publish_runs").fetchone()
    assert row is not None
    assert row[0]["sheets"] == "failed"
    assert row[0]["html"] == "published"
