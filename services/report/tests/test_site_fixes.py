import re
from pathlib import Path

from conftest import Seeder
from openpyxl import load_workbook

from report.build import build_report
from report.config import ReportSettings
from report.excel import write_workbook
from report.labels import human_value
from report.repository import load_report_data
from report.site_pages import TEMPLATES_DIR
from report.tables import build_sheets


def _norm(raw: str, scale: int, currency: str = "USD") -> dict[str, object]:
    return {
        "amount_minor_units": int(float(raw) * scale * 100),
        "currency": currency,
        "raw_numeric": raw,
        "scale_factor": scale,
    }


def _site(settings: ReportSettings) -> Path:
    return settings.dist_dir / "site"


def test_hero_caption_matches_the_document_it_links_to(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    first = seed.document("alphabet")
    seed.value(first, "company_name", "Alphabet Inc.")
    seed.value(first, "cash", "56,334", normalized=_norm("56334", 1_000_000), currency="USD")
    second = seed.document("amazon")
    seed.value(second, "company_name", "Amazon.com, Inc.")
    seed.value(second, "cash", "78,213", normalized=_norm("78213", 1_000_000), currency="USD")
    build_report(report_settings, target="html")
    html = (_site(report_settings) / "index.html").read_text()
    href = re.search(r'<figure class="page hero">\s*<a href="docs/([0-9a-f]{64})\.html#', html)
    assert href is not None
    caption = re.search(r"<figcaption>(.*?)</figcaption>", html)
    assert caption is not None
    company, amount = (("Alphabet", "$56.3 billion"), ("Amazon", "$78.2 billion"))[
        0 if href.group(1) == first else 1
    ]
    assert company in caption.group(1) and amount in caption.group(1)
    assert "$78.2 billion" not in caption.group(1) or company == "Amazon"
    assert f"docs/{href.group(1)}.html" in html


def test_citations_are_not_shared_between_documents_with_the_same_field(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    cited = seed.document("cited")
    seed.value(cited, "cash", "10")
    plain = seed.document("plain")
    seed.metadata_value(plain, "cash", "20")
    build_report(report_settings, target="html")
    cited_page = (_site(report_settings) / "docs" / f"{cited}.html").read_text()
    plain_page = (_site(report_settings) / "docs" / f"{plain}.html").read_text()
    assert 'href="#f-cash"' in cited_page
    assert 'href="#f-cash"' not in plain_page
    assert '<tr id="f-cash">' in plain_page


def test_human_values_carry_units_and_one_number_format() -> None:
    big = human_value("78,213", "USD", _norm("78213", 1_000_000))
    assert (big.display, big.reported) == ("$78.2 billion", "78,213 (in millions)")
    eu = human_value("5.866,00", "EUR", _norm("5866.00", 1, "EUR"))
    assert (eu.display, eu.reported) == ("\u20ac5,866.00", "5,866.00")
    gbp = human_value("11,324.50", "GBP", _norm("11324.50", 1, "GBP"))
    assert gbp.display == "\u00a311,324.50"
    thousands = human_value("1,250", "USD", _norm("1250", 1000))
    assert thousands.display == "$1.3 million" and thousands.reported == "1,250 (in thousands)"
    small = human_value("500", "USD", _norm("500", 1000))
    assert small.display == "$500,000"
    assert human_value("ACME", None, "ACME").display == "ACME"
    assert human_value("12", None, {"raw_numeric": "12", "scale_factor": 1}).display == "12"


def test_document_page_shows_units_labels_and_alt_text(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("units", form_type="10-Q")
    seed.value(doc, "company_name", "Acme Corp.")
    seed.value(
        doc, "cash_equivalents", "78,213", normalized=_norm("78213", 1_000_000), currency="USD"
    )
    seed.value(doc, "total", "5.866,00", normalized=_norm("5866.00", 1, "EUR"), currency="EUR")
    build_report(report_settings, target="html")
    html = (_site(report_settings) / "docs" / f"{doc}.html").read_text()
    assert "$78.2 billion" in html and "78,213 (in millions)" in html
    assert "\u20ac5,866.00" in html and ">5.866,00<" not in html
    assert ">Cash and cash equivalents</a>" in html
    alt = re.search(r'alt="(Page 1 of [^"]*)"', html)
    assert alt is not None
    assert "Acme Corp. - 10-Q" in alt.group(1) and "highlighted:" in alt.group(1)
    assert "Cash and cash equivalents" in alt.group(1)


def test_index_sorts_documents_and_states_data_date(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    docs = {}
    for name, company, date in (
        ("a1", "Zeta Co", "2026-03-01"),
        ("a2", "Alpha Co", "2025-05-01"),
        ("a3", "Alpha Co", "2026-04-01"),
    ):
        doc = seed.document(name)
        seed.value(doc, "company_name", company)
        seed.metadata_value(doc, "filing_date", date)
        docs[name] = doc
    build_report(report_settings, target="html")
    html = (_site(report_settings) / "index.html").read_text()
    order = [m for m in re.findall(r'docs/([0-9a-f]{64})\.html"', html)]
    assert order == [docs["a3"], docs["a2"], docs["a1"]]
    assert re.search(r"Data as of \d{4}-\d{2}-\d{2}", html)


def test_copy_does_not_overclaim(report_settings: ReportSettings, seed: Seeder) -> None:
    seed.full_dataset()
    build_report(report_settings, target="html")
    html = (_site(report_settings) / "index.html").read_text()
    assert "exact spot" not in html
    assert "labelled as such" in html


def test_proof_link_script_validates_the_document_id() -> None:
    script = (TEMPLATES_DIR / "proof-link.js").read_text()
    assert "/^[0-9a-f]{64}$/" in script
    assert "encodeURIComponent" in script


def test_stylesheet_has_a_mobile_layout() -> None:
    css = (TEMPLATES_DIR / "style.css").read_text()
    block = css[css.index("@media (max-width: 700px)") :]
    assert re.search(r"\.viewer\s*\{\s*grid-template-columns:\s*1fr", block)
    assert re.search(r"\.headline\s*\{[^}]*flex-wrap:\s*wrap", block)
    assert re.search(r"\.values\s*\{[^}]*position:\s*static[^}]*overflow-x:\s*auto", block)
    assert re.search(r"\.page img[^{]*\{[^}]*width:\s*100%", block)


def test_workbook_shows_numbers_without_recalculation(
    report_settings: ReportSettings, seed: Seeder, conn, tmp_path: Path
) -> None:
    seed.full_dataset()
    path = tmp_path / "r.xlsx"
    write_workbook(build_sheets(load_report_data(conn), "https://s.example/"), path)
    cached = load_workbook(path, data_only=True)
    summary = {
        row[0].value: row[1].value for row in cached["Executive_Summary"].iter_rows(min_row=2)
    }
    assert summary["Verified values"] == 3
    assert summary["Values read from a document"] == 3
    assert summary["Reconciliation batches"] == 1
    assert summary["Batches with every row accounted for"] == 1
    assert summary["Review queue backlog"] == 2
    assert summary["Average benchmark accuracy"] != "n/a"
    assert cached["Reconciliation_Audit"]["K2"].value == "PASS"
    live = load_workbook(path)
    assert live["Executive_Summary"]["C2"].value == "=SUM(Verified_Facts!I:I)"
    assert live.calculation.fullCalcOnLoad is True


def test_benchmark_sheet_and_rows_are_dropped_without_runs(
    report_settings: ReportSettings, seed: Seeder, conn, tmp_path: Path
) -> None:
    doc = seed.document("nobench")
    seed.value(doc, "total", "1")
    sheets = build_sheets(load_report_data(conn), "https://s.example/")
    summary = next(s for s in sheets if s.name == "Executive_Summary")
    assert not any(r[0] in ("Benchmark runs", "Average benchmark accuracy") for r in summary.rows)
    assert "Benchmark_Results" not in [s.name for s in sheets]


def test_workbook_facts_carry_labels_values_and_scale(
    report_settings: ReportSettings, seed: Seeder, conn, tmp_path: Path
) -> None:
    doc = seed.document("wb")
    seed.value(
        doc, "cash_equivalents", "78,213", normalized=_norm("78213", 1_000_000), currency="USD"
    )
    seed.value(doc, "total", "5.866,00", normalized=_norm("5866.00", 1, "EUR"), currency="EUR")
    path = tmp_path / "r.xlsx"
    write_workbook(build_sheets(load_report_data(conn), "https://s.example/"), path)
    sheet = load_workbook(path, data_only=True)["Verified_Facts"]
    header = [c.value for c in sheet[1]]
    rows = [
        dict(zip(header, [c.value for c in r], strict=True)) for r in sheet.iter_rows(min_row=2)
    ]
    cash = next(r for r in rows if r["field_path"] == "cash_equivalents")
    assert cash["field_label"] == "Cash and cash equivalents"
    assert cash["value_display"] == "$78.2 billion"
    assert cash["value_reported"] == "78,213 (in millions)"
    assert cash["value_number"] == 78_213_000_000 and cash["table_scale"] == 1_000_000
    total = next(r for r in rows if r["field_path"] == "total")
    assert total["value_display"] == "\u20ac5,866.00" and total["value_number"] == 5866


def test_metadata_proof_link_lands_on_its_row(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("meta")
    seed.metadata_value(doc, "cik", "0000900001")
    build_report(report_settings, target="html")
    html = (_site(report_settings) / "docs" / f"{doc}.html").read_text()
    assert 'id="f-cik"' in html


def test_rejections_of_the_wrong_column_have_their_own_plain_labels() -> None:
    from report.labels import reason_label

    assert reason_label("PERIOD_MISMATCH") == "Cited column is not the reporting period"
    assert reason_label("SEGMENT_MISMATCH") == "Cited column is a segment, not the total"
    assert reason_label("LABEL_MISMATCH") == "Cited row does not name the field"
    assert reason_label("SCOPE_MISMATCH") == "Cited sentence limits the amount to part of the whole"
    assert reason_label("VALUE_MISMATCH") == "The value did not match the cited words"


def test_hero_crop_is_cut_from_the_full_size_page_raster(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("sharp")
    seed.value(doc, "cash", "56,334", normalized=_norm("56334", 1_000_000), currency="USD")
    build_report(report_settings, target="html")
    heroes = list((_site(report_settings) / "assets" / "pages").glob("*_hero.webp"))
    assert len(heroes) == 1
    from PIL import Image

    with Image.open(heroes[0]) as image:
        # the 1700 px raster gives a 578 px crop shown at twice its size; the 1200 px WebP
        # would give 408 px at twice its size, which is 816
        assert image.width > 816
