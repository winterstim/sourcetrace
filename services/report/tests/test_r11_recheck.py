"""Values stored under older guards are marked, and the headline counts only rechecked ones."""

import json
from datetime import UTC, datetime
from pathlib import Path

from conftest import Seeder
from openpyxl import load_workbook  # type: ignore[import-untyped]

from core_verify import GUARD_VERSION
from report.build import build_report
from report.config import ReportSettings
from report.models import Fact, ReportData
from report.site_data import compute_metrics
from report.tables import FACTS_HEADERS, build_sheets

MARK = "not rechecked under current rules"


def _fact(extraction_id: str, **overrides: object) -> Fact:
    base: dict[str, object] = {
        "extraction_id": extraction_id,
        "doc_id": "d" * 64,
        "doc_type": "sec_filing",
        "field_path": extraction_id,
        "value_raw": "v",
        "value_normalized": "v",
        "currency": None,
        "citation_id": "c" + extraction_id,
        "page_num": 1,
        "bbox_norm": (0.1, 0.1, 0.2, 0.2),
        "match_method": "exact",
        "match_score": 1.0,
        "image_path": None,
        "verified_at": datetime(2026, 1, 1, tzinfo=UTC),
    }
    base.update(overrides)
    return Fact(**base)  # type: ignore[arg-type]


def _data() -> ReportData:
    return ReportData(
        facts=[
            _fact("now", guard_version=GUARD_VERSION),
            _fact("old", guard_version="2026.01.01-1"),
            _fact("none", guard_version=None),
            _fact(
                "meta",
                citation_id=None,
                page_num=None,
                bbox_norm=None,
                match_method=None,
                provenance="metadata",
                guard_version=None,
            ),
        ]
    )


def test_a_value_is_rechecked_only_under_the_current_guard_version() -> None:
    by_id = {f.extraction_id: f.rechecked for f in _data().facts}
    # A value from registry metadata is never judged by the document guards.
    assert by_id == {"now": True, "old": False, "none": False, "meta": True}


def test_the_metrics_count_rechecked_and_other_values_apart() -> None:
    metrics = compute_metrics(_data())
    assert metrics.verified_values == 4
    # The metadata value is in none of the two groups; it is counted on its own.
    assert (metrics.rechecked_values, metrics.not_rechecked_values) == (1, 2)
    assert metrics.metadata_values == 1


def test_the_workbook_has_a_rechecked_column_and_counts_both_groups() -> None:
    sheets = {s.name: s for s in build_sheets(_data(), "https://example.test/")}
    facts = sheets["Verified_Facts"]
    assert FACTS_HEADERS[-1] == "rechecked"
    column = facts.headers.index("rechecked")
    assert [row[column] for row in facts.rows] == ["yes", "no", "no", "n/a"]
    summary = {row[0]: row[1] for row in sheets["Executive_Summary"].rows}
    assert summary["Values verified under the current rules"] == 1
    assert summary["Values not rechecked under the current rules"] == 2
    assert summary["Values from SEC EDGAR metadata (not judged by the document rules)"] == 1


def test_the_site_marks_a_value_that_was_not_rechecked(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("sec")
    seed.value(doc, "invoice.total", "1", guard=GUARD_VERSION)
    seed.value(doc, "invoice.tax", "2", guard="2026.01.01-1", bbox=(0.2, 0.2, 0.3, 0.3))
    seed.value(doc, "invoice.note", "3", guard=None, bbox=(0.4, 0.4, 0.5, 0.5))
    build_report(report_settings, target="html")
    site = report_settings.dist_dir / "site"
    page = (site / "docs" / f"{doc}.html").read_text()
    assert page.count(f'<span class="stale">{MARK}</span>') == 2
    values = {v["field_path"]: v for v in json.loads((site / "data" / "values.json").read_text())}
    assert [values[k]["rechecked"] for k in ("invoice.total", "invoice.tax", "invoice.note")] == [
        True,
        False,
        False,
    ]
    index = (site / "index.html").read_text()
    assert "<strong>1</strong> <span>values verified under the current rules" in index
    assert "<strong>2</strong> <span>values verified under earlier rules" in index
    metrics = json.loads((site / "data" / "metrics.json").read_text())
    assert metrics["verified_values"] == 3 and metrics["rechecked_values"] == 1


def test_a_site_with_every_value_rechecked_shows_no_marker(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("sec")
    seed.value(doc, "invoice.total", "1")
    build_report(report_settings, target="html")
    site = report_settings.dist_dir / "site"
    assert MARK not in (site / "docs" / f"{doc}.html").read_text()
    assert "earlier rules" not in (site / "index.html").read_text()


def test_the_built_workbook_carries_the_column(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("sec")
    seed.value(doc, "invoice.total", "1")
    seed.value(doc, "invoice.tax", "2", guard="old", bbox=(0.2, 0.2, 0.3, 0.3))
    build_report(report_settings, target="excel")
    path = Path(report_settings.dist_dir) / "portfolio_report.xlsx"
    sheet = load_workbook(path)["Verified_Facts"]
    headers = [c.value for c in sheet[1]]
    column = headers.index("rechecked")
    assert sorted(str(row[column].value) for row in sheet.iter_rows(min_row=2)) == ["no", "yes"]


def test_the_site_headline_counts_metadata_values_apart(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("sec")
    seed.value(doc, "invoice.total", "1", guard=GUARD_VERSION)
    seed.metadata_value(doc, "cik", "0000900001")
    build_report(report_settings, target="html")
    site = report_settings.dist_dir / "site"
    index = (site / "index.html").read_text()
    assert "<strong>1</strong> <span>values verified under the current rules" in index
    assert "<strong>1</strong> <span>values taken from SEC EDGAR metadata" in index
    metrics = json.loads((site / "data" / "metrics.json").read_text())
    assert (metrics["rechecked_values"], metrics["metadata_values"]) == (1, 1)
