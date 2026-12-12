import json
from datetime import UTC, datetime
from pathlib import Path

from conftest import Seeder
from openpyxl import load_workbook

from report.build import build_report
from report.config import ReportSettings
from report.excel import write_workbook
from report.gates import check_precision_labels
from report.labels import document_title
from report.models import Fact, ReportData
from report.repository import load_report_data
from report.site_data import compute_metrics
from report.tables import build_sheets

HTML = "text/html"


def _mixed(seed: Seeder) -> tuple[str, str]:
    pdf = seed.document("pdf-doc")
    seed.value(pdf, "invoice.total", "1,250.00", bbox=(0.62, 0.81, 0.78, 0.84))
    html = seed.document("html-doc", mime_type=HTML, form_type="10-K")
    seed.value(html, "total_revenue", "482,500", bbox=(0.08, 0.30, 0.92, 0.32))
    seed.value(html, "operating_income", "74,125", bbox=(0.08, 0.40, 0.92, 0.42))
    seed.metadata_value(html, "cik", "0000900001")
    return pdf, html


def test_html_boxes_are_line_level_and_pdf_boxes_are_exact(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    _mixed(seed)
    build_report(report_settings, target="html")
    site = report_settings.dist_dir / "site"
    citations = json.loads((site / "data" / "citations.json").read_text())
    assert sorted(c["precision"] for c in citations) == ["line", "line", "token"]
    metrics = json.loads((site / "data" / "metrics.json").read_text())
    assert metrics["exact_highlights"] == 1 and metrics["line_highlights"] == 2
    assert metrics["exact_highlight_rate"] == round(1 / 3, 6)


def test_html_citations_from_exact_geometry_are_token_precise(
    report_settings: ReportSettings, seed: Seeder, conn
) -> None:
    exact = seed.document("html-exact", mime_type=HTML, form_type="10-K")
    seed.value(exact, "total_revenue", "482,500", bbox=(0.30, 0.30, 0.36, 0.31))
    old = seed.document("html-old", mime_type=HTML, form_type="10-K")
    seed.value(old, "total_revenue", "482,500", bbox=(0.08, 0.30, 0.92, 0.32))
    conn.execute(
        "UPDATE extract.citations SET bbox_precision = 'token' WHERE doc_id = %s", (exact,)
    )
    conn.commit()
    precision = {f.doc_id: f.bbox_precision for f in load_report_data(conn).facts}
    assert precision == {exact: "token", old: "line"}


def test_site_copy_separates_exact_from_line_level(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    pdf, html = _mixed(seed)
    build_report(report_settings, target="html")
    site = report_settings.dist_dir / "site"
    index = (site / "index.html").read_text()
    assert "of document values with an exact highlight on the number" in index
    assert "33.3%" in index
    assert "document values with a line-level highlight (the whole line)" in index
    assert "values with a highlighted source" not in index
    page = (site / "docs" / f"{html}.html").read_text()
    assert "line-level highlight" in page
    assert 'class="line"' in page
    assert "(line-level highlight)" in page
    pdf_page = (site / "docs" / f"{pdf}.html").read_text()
    assert "line-level" not in pdf_page and 'class="line"' not in pdf_page


def test_only_line_level_values_never_read_as_exact(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    html = seed.document("only-html", mime_type=HTML)
    seed.value(html, "total_revenue", "1", bbox=(0.08, 0.30, 0.92, 0.32))
    build_report(report_settings, target="html")
    index = (report_settings.dist_dir / "site" / "index.html").read_text()
    assert "0.0%" in index
    assert "100.0%" not in index


def test_gate_fails_when_a_line_level_page_does_not_say_so(
    report_settings: ReportSettings, seed: Seeder, conn, tmp_path: Path
) -> None:
    _pdf, html = _mixed(seed)
    data = load_report_data(conn)
    site = tmp_path / "site"
    (site / "docs").mkdir(parents=True)
    (site / "docs" / f"{html}.html").write_text("<p>no label here</p>")
    failures = check_precision_labels(data, site)
    assert [f.gate for f in failures] == ["bbox_precision"]
    (site / "docs" / f"{html}.html").write_text("<p>a line-level highlight</p>")
    assert check_precision_labels(data, site) == []


def test_workbook_and_site_use_one_coverage_definition(
    report_settings: ReportSettings, seed: Seeder, conn, tmp_path: Path
) -> None:
    _mixed(seed)
    data = load_report_data(conn)
    sheets = build_sheets(data, "https://site.example/")
    facts = next(s for s in sheets if s.name == "Verified_Facts")
    summary = next(s for s in sheets if s.name == "Executive_Summary")
    metrics = compute_metrics(data)

    headers = facts.headers
    source, highlight, page = (headers.index(h) for h in ("source", "highlight", "page_num"))
    document_rows = [r for r in facts.rows if r[source] == "document"]
    assert len(document_rows) == 3  # the metadata value is not part of the denominator
    exact = sum(1 for r in document_rows if r[highlight] == "exact")
    line = sum(1 for r in document_rows if r[highlight] == "line")
    cited = sum(1 for r in document_rows if isinstance(r[page], int) and r[page] >= 1)
    assert (exact, line) == (metrics.exact_highlights, metrics.line_highlights)
    assert cited / len(document_rows) == metrics.bbox_coverage
    assert round(exact / len(document_rows), 6) == metrics.exact_highlight_rate

    labels = {row[0]: row[2].text for row in summary.rows}  # type: ignore[union-attr]
    static = {row[0]: row[1] for row in summary.rows}
    assert static["Values with an exact highlight"] == metrics.exact_highlights
    assert static["Values with a line-level highlight"] == metrics.line_highlights
    assert static["Source coverage"] == metrics.bbox_coverage
    assert static["Exact highlight rate"] == metrics.exact_highlight_rate
    assert labels["Source coverage"] == "=IFERROR(C4/C3,0)"
    assert labels["Values read from a document"] == '=COUNTIFS(Verified_Facts!J:J,"document")'
    path = tmp_path / "r.xlsx"
    write_workbook(sheets, path)
    assert load_workbook(path)["Verified_Facts"]["I1"].value == "value_count"


def test_review_queue_tab_uses_the_same_plain_labels_as_the_site(
    report_settings: ReportSettings, seed: Seeder, conn
) -> None:
    doc = seed.document("rq")
    seed.value(doc, "invoice.number", "1")
    seed.review(doc, "invoice.total", "VALUE_MISMATCH")
    sheets = build_sheets(load_report_data(conn), "https://site.example/")
    review = next(s for s in sheets if s.name == "Review_Queue")
    assert review.headers == ("source", "reason", "item_count")
    assert review.rows == [
        ["Document extraction", "The value did not match the cited words", 1],
    ]


def _fact(field_path: str, value: str) -> Fact:
    return Fact(
        extraction_id=field_path,
        doc_id="d" * 64,
        doc_type="sec_filing",
        field_path=field_path,
        value_raw=value,
        value_normalized=value,
        currency=None,
        citation_id="c",
        page_num=1,
        bbox_norm=(0.1, 0.1, 0.2, 0.2),
        match_method="exact",
        match_score=1.0,
        image_path=None,
        verified_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_title_names_the_form_type() -> None:
    facts = [_fact("company_name", "Acme Inc."), _fact("filing_date", "2026-02-24")]
    assert (
        document_title("sec_filing", "d" * 64, facts, form_type="10-Q")
        == "Acme Inc. - 10-Q, filed 2026-02-24"
    )
    assert (
        document_title("sec_filing", "d" * 64, facts) == "Acme Inc. - SEC filing, filed 2026-02-24"
    )
    assert ReportData(facts=facts).facts[0].form_type is None


def test_site_documents_carry_the_form_type_from_ingest(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("titled", mime_type=HTML, form_type="10-K")
    seed.value(doc, "company_name", "Acme Inc.")
    build_report(report_settings, target="html")
    documents = json.loads(
        (report_settings.dist_dir / "site" / "data" / "documents.json").read_text()
    )
    assert documents[0]["title"].startswith("Acme Inc. - 10-K")
