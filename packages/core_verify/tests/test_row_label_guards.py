"""A cited cell must be on the row of its field, be a whole amount, and be read in its scale.

The tables are small copies of the shapes of five real quarterly and annual reports: a
statement with cost and revenue rows, a geography table whose bare "Total" row is named only by
its caption, a segment note with segment columns, a table of shares next to a table of
amounts, a growth table under a "Net Sales:" heading, and running text with "$94.6 billion".
"""

from pathlib import Path

import pytest

from core_verify import (
    FieldCandidate,
    FieldLabels,
    ParsedDocument,
    ParsedPage,
    TokenCitation,
    document_period,
    parse_document,
    verify_extraction_with_scale_guard,
)
from core_verify.html_split import CARRIED_SCALE_PREFIX

_DOC_ID = "ef" * 32
_COVER = "FORM 10-Q QUARTERLY REPORT For the quarterly period ended September 30, 2026"
_REVENUE = FieldLabels(
    (r"(?:total |consolidated )?(?:net )?(?:revenues?|sales)",),
    (r"(?<!unearned )(?<!cost of )\brevenues?\b", r"\bnet sales\b"),
)
_OPERATING = FieldLabels(
    (r"(?:total |consolidated )?(?:operating income|income from operations)(?:\s*/?\s*\(loss\))?",),
    (r"\boperating income\b",),
)
_CASH = FieldLabels(
    (r"(?:total )?cash and cash equivalents(?:,? (?:at )?end of (?:the )?(?:period|year))?",),
    (r"\bcash and cash equivalents\b",),
)
_LABELS = {"total_revenue": _REVENUE, "operating_income": _OPERATING, "cash_equivalents": _CASH}
_FIELDS = set(_LABELS)
_TOTALS = {"total_revenue", "operating_income"}


def _row(*cells: str) -> str:
    return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


def _parse(tmp_path: Path, body: str, name: str = "doc", **kwargs: int) -> ParsedDocument:
    path = tmp_path / f"{name}.html"
    path.write_text(f"<html><body><p>{_COVER}</p>{body}</body></html>", encoding="utf-8")
    return parse_document(path, _DOC_ID, cache_dir=tmp_path / f"cache-{name}", **kwargs)


def _page_with(doc: ParsedDocument, phrase: str) -> ParsedPage:
    return next(p for p in doc.pages if phrase in p.text)


def _ids(page: ParsedPage, phrase: str, nth: int = 0) -> list[str]:
    words = phrase.split()
    texts = [t.text for t in page.tokens]
    hits = [i for i in range(len(texts)) if texts[i : i + len(words)] == words]
    assert len(hits) > nth, f"{phrase!r} not found on page {page.page_num}"
    return [page.tokens[hits[nth] + k].token_id for k in range(len(words))]


def _verify(
    doc: ParsedDocument,
    phrase: str,
    *,
    field: str = "total_revenue",
    value: str | None = None,
    nth: int = 0,
    scale: tuple[str, int] | None = None,
    scale_nth: int = 0,
    page: ParsedPage | None = None,
) -> tuple[bool, str]:
    page = page or _page_with(doc, phrase.split()[0])
    scale_citation = None
    factor = 1
    if scale is not None:
        scale_phrase, factor = scale
        scale_citation = TokenCitation(
            page_num=page.page_num,
            token_ids=_ids(page, scale_phrase, scale_nth),
            source_quote=scale_phrase,
        )
    cand = FieldCandidate(
        field_path=field,
        value=value if value is not None else phrase.replace(",", ""),
        value_type="currency",
        currency="USD",
        scale_factor=factor,
        scale_citation=scale_citation,
        citation=TokenCitation(
            page_num=page.page_num, token_ids=_ids(page, phrase, nth), source_quote=phrase
        ),
    )
    report = verify_extraction_with_scale_guard(
        doc,
        [cand],
        scale_field_paths=_FIELDS,
        period_field_paths=_FIELDS,
        total_field_paths=_TOTALS,
        document_form_type="10-Q",
        field_labels=_LABELS,
    )
    if report.verified:
        return True, ""
    rejection = report.rejected[0]
    return False, f"{rejection.reason_code} {rejection.reason_detail}"


def _millions(
    doc: ParsedDocument, phrase: str, field: str = "total_revenue", nth: int = 0
) -> tuple[bool, str]:
    page = doc.pages[0]
    texts = {t.text for t in page.tokens}
    note = "(In millions)" if "(In" in texts else "(in millions)"
    return _verify(doc, phrase, field=field, nth=nth, scale=(note, 1_000_000), page=page)


# --- A: the row label -------------------------------------------------------------------------

_STATEMENT = (
    "<p>(in millions)</p><table>"
    + _row("", "Three Months Ended September 30, 2026", "Three Months Ended September 30, 2025")
    + _row("Net sales", "$ 109,417", "$ 102,466")
    + _row("Total cost of sales", "$ 58,000", "$ 55,000")
    + _row("Gross margin", "$ 51,417", "$ 47,466")
    + _row("Total net sales", "$ 109,417", "$ 102,466")
    + _row("Total operating expenses", "$ 15,722", "$ 14,500")
    + _row("Operating income", "$ 35,695", "$ 32,966")
    + _row("Total", "$ 99,999", "$ 88,888")
    + "</table>"
)


@pytest.mark.parametrize(
    ("number", "field"),
    [
        ("58,000", "total_revenue"),
        ("15,722", "total_revenue"),
        ("51,417", "total_revenue"),
        ("35,695", "total_revenue"),
        ("109,417", "operating_income"),
        ("58,000", "operating_income"),
        ("109,417", "cash_equivalents"),
    ],
)
def test_cell_on_another_row_does_not_verify_for_the_field(
    tmp_path: Path, number: str, field: str
) -> None:
    ok, detail = _millions(_parse(tmp_path, _STATEMENT), number, field)
    if number == "109,417":
        nth = 0
        ok, detail = _millions(_parse(tmp_path, _STATEMENT, "b"), number, field, nth)
    assert not ok and "Label mismatch" in detail


@pytest.mark.parametrize(
    ("number", "field"),
    [("109,417", "total_revenue"), ("35,695", "operating_income")],
)
def test_cell_on_the_row_of_the_field_verifies(tmp_path: Path, number: str, field: str) -> None:
    ok, detail = _millions(_parse(tmp_path, _STATEMENT), number, field)
    assert ok, detail


def test_bare_total_without_heading_or_caption_is_not_a_revenue(tmp_path: Path) -> None:
    ok, detail = _millions(_parse(tmp_path, _STATEMENT), "99,999")
    assert not ok and "Label mismatch" in detail


_GEOGRAPHY = (
    "<p>Revenue, classified by the major geographic areas in which our customers were "
    "located, was as follows:</p><table>"
    + _row("(In millions)", "", "")
    + _row("Three Months Ended September 30,", "2026", "2025")
    + _row("United States (a)", "$ 49,459", "$ 40,077")
    + _row("Other countries", "42,820", "37,596")
    + _row("Total", "$ 92,279", "$ 77,673")
    + "</table>"
)
_UNEARNED = (
    "<p>The following table outlines the expected future recognition of unearned "
    "revenue as of September 30, 2026:</p><table>"
    + _row("(In millions)", "", "")
    + _row("Three Months Ending", "", "")
    + _row("December 31, 2026", "$ 30,299", "")
    + _row("Thereafter", "2,697", "")
    + _row("Total", "$ 69,563", "")
    + "</table>"
)


def test_bare_total_is_named_by_its_caption(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _GEOGRAPHY)
    assert _millions(doc, "92,279")[0]
    ok, detail = _millions(doc, "92,279", "operating_income")
    assert not ok and "Label mismatch" in detail


def test_bare_total_under_a_caption_of_another_measure_is_rejected(tmp_path: Path) -> None:
    ok, detail = _millions(_parse(tmp_path, _UNEARNED), "69,563")
    assert not ok and "Label mismatch" in detail


_BLOCKS = (
    "<table>"
    + _row("(In millions)", "", "")
    + _row("", "Three Months Ended September 30, 2026", "Three Months Ended September 30, 2025")
    + _row("Net Sales:", "", "")
    + _row("North America", "$ 112,852", "$ 106,267")
    + _row("International", "43,108", "40,896")
    + _row("Consolidated", "$ 201,944", "$ 180,169")
    + _row("Year-over-year Percentage Growth:", "", "")
    + _row("North America", "6", "11")
    + _row("International", "5", "14")
    + _row("Consolidated", "12", "13")
    + "</table>"
)
_OPERATING_BLOCK = (
    "<table>"
    + _row("(In millions)", "", "")
    + _row("", "Three Months Ended September 30, 2026", "Three Months Ended September 30, 2025")
    + _row("Operating Income:", "", "")
    + _row("North America", "$ 8,723", "$ 4,789")
    + _row("AWS", "11,434", "17,773")
    + _row("Consolidated", "$ 28,076", "$ 17,422")
    + "</table>"
)


def test_consolidated_row_is_named_by_its_heading(tmp_path: Path) -> None:
    assert _millions(_parse(tmp_path, _BLOCKS), "201,944")[0]
    assert _millions(_parse(tmp_path, _OPERATING_BLOCK, "op"), "28,076", "operating_income")[0]


@pytest.mark.parametrize(
    ("number", "field"),
    [
        ("112,852", "total_revenue"),
        ("43,108", "total_revenue"),
        ("201,944", "operating_income"),
    ],
)
def test_segment_and_foreign_heading_rows_do_not_verify(
    tmp_path: Path, number: str, field: str
) -> None:
    ok, _detail = _millions(_parse(tmp_path, _BLOCKS), number, field)
    assert not ok


@pytest.mark.parametrize(
    ("number", "field"), [("8,723", "operating_income"), ("28,076", "total_revenue")]
)
def test_segment_row_and_wrong_measure_under_operating_income_heading(
    tmp_path: Path, number: str, field: str
) -> None:
    ok, _detail = _millions(_parse(tmp_path, _OPERATING_BLOCK), number, field)
    assert not ok


def test_consolidated_growth_row_is_not_revenue(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _BLOCKS)
    ok, detail = _millions(doc, "12", nth=0)
    assert not ok and ("Label mismatch" in detail or "Cell mismatch" in detail)


# --- B: segment columns -----------------------------------------------------------------------

_SEGMENT_COLUMNS = (
    "<table>"
    + _row("", "Compute & Networking", "Graphics", "Total")
    + _row("(In millions)", "", "", "")
    + _row("Three Months Ended September 30, 2026", "", "", "")
    + _row("Revenue", "$ 105,970", "$ 9,874", "$ 115,844")
    + _row("Operating income", "$ 75,336", "$ 5,336", "$ 80,672")
    + "</table>"
)
_INCOME_STATEMENT = (
    "<table>"
    + _row("(In millions)", "", "")
    + _row("", "Three Months Ended September 30, 2026", "Three Months Ended September 30, 2025")
    + _row("Revenue", "$ 115,844", "$ 57,006")
    + _row("Operating income", "$ 77,520", "$ 38,000")
    + "</table>"
)


@pytest.mark.parametrize(
    ("number", "field"), [("80,672", "operating_income"), ("115,844", "total_revenue")]
)
def test_total_column_of_a_segment_table_is_not_consolidated(
    tmp_path: Path, number: str, field: str
) -> None:
    ok, detail = _millions(_parse(tmp_path, _SEGMENT_COLUMNS), number, field)
    assert not ok and "segment columns" in detail


def test_statement_without_segment_columns_verifies(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _INCOME_STATEMENT)
    assert _millions(doc, "77,520", "operating_income")[0]
    assert _millions(doc, "115,844")[0]


# --- C: percentages ---------------------------------------------------------------------------

_PERCENT = (
    "<p>The following table presents revenues by geography:</p><p>(in millions)</p><table>"
    + _row("", "Three Months Ended September 30, 2026", "", "")
    + _row("United States", "$ 67,681", "53", "%")
    + _row("EMEA", "32,695", "26", "")
    + _row("Total revenues", "$ 127,577", "100", "%")
    + "</table>"
)
_SHARE_OF_REVENUE = (
    "<p>The table sets forth certain items expressed as a percentage of revenue. "
    "(In millions)</p><table>"
    + _row("", "Three Months Ended September 30, 2026", "Three Months Ended September 30, 2025")
    + _row("Revenue", "100.0", "100.0")
    + _row("Operating income", "66.9", "63.1")
    + "</table>"
)
_PERCENTAGE_ROWS = (
    "<p>(in millions)</p><table>"
    + _row("", "2026", "Change", "2025")
    + _row("Total net sales", "$ 478,834", "9 %", "$ 438,000")
    + _row("Percentage of total net sales", "100", "", "100")
    + "</table>"
)


@pytest.mark.parametrize("number", ["53", "26", "100"])
def test_percent_cells_do_not_verify(tmp_path: Path, number: str) -> None:
    ok, _detail = _millions(_parse(tmp_path, _PERCENT), number)
    assert not ok


def test_amount_next_to_its_share_still_verifies(tmp_path: Path) -> None:
    assert _millions(_parse(tmp_path, _PERCENT), "127,577")[0]


@pytest.mark.parametrize(
    ("number", "field"), [("100.0", "total_revenue"), ("66.9", "operating_income")]
)
def test_table_introduced_as_percentages_does_not_verify(
    tmp_path: Path, number: str, field: str
) -> None:
    ok, detail = _millions(_parse(tmp_path, _SHARE_OF_REVENUE), number, field)
    assert not ok and "percent" in detail.lower()


def test_percentage_row_does_not_verify(tmp_path: Path) -> None:
    ok, _detail = _millions(_parse(tmp_path, _PERCENTAGE_ROWS), "100", nth=0)
    assert not ok


def test_scale_note_is_not_carried_into_a_percentage_table(tmp_path: Path) -> None:
    filler = "".join(f"<p>Paragraph {i} " + "supply chain demand " * 25 + "</p>" for i in range(20))
    percent_table = (
        "<table>"
        + _row("", "2026", "2025")
        + _row("Revenue", "100.0 %", "100.0 %")
        + _row("Operating income", "66.9", "63.1")
        + "</table>"
    )
    amount_table = (
        "<table>"
        + _row("", "2026", "2025")
        + _row("Revenue", "115,844", "57,006")
        + _row("Total", "5", "6")
        + "</table>"
    )
    caption_table = (
        "<p>Expenses as a percentage of revenue were as follows:</p><table>"
        + _row("", "2026", "2025")
        + _row("Cost of revenue", "25.2", "26.6")
        + "</table>"
    )
    html = (
        f"<p>(in millions)</p>{filler}<hr>{amount_table}<p>Between.</p>"
        f"{percent_table}<p>Between again.</p>{caption_table}"
    )
    doc = _parse(tmp_path, html, html_page_max_chars=3_000)
    page = _page_with(doc, "Cost of revenue")
    assert page.text.count(CARRIED_SCALE_PREFIX) == 1
    text = page.text
    assert text.index(CARRIED_SCALE_PREFIX) < text.index("Revenue 115,844")
    assert text.index("Revenue 115,844") < text.index("Revenue 100.0 %")
    assert len(page.tables) == 3


# --- E: running text --------------------------------------------------------------------------

_PROSE = (
    "<p>Total revenue was $94.6 billion for the quarter ended September 30, 2026. "
    "Net income was $41.2 billion for the quarter ended September 30, 2026. "
    "Cash and cash equivalents were $20.3 billion and $18.9 billion as of September 30, 2026 "
    "and June 30, 2026. Revenue was $77,673.</p>"
)


def test_prose_figure_needs_a_scale_word_the_candidate_uses(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _PROSE)
    page = doc.pages[0]
    ok, detail = _verify(doc, "$94.6", value="94.6", page=page)
    assert not ok and "scale word" in detail
    ok, detail = _verify(doc, "$94.6", value="94.6", scale=("billion", 1_000_000), page=page)
    assert not ok
    ok, detail = _verify(doc, "$94.6", value="94.6", scale=("billion", 1_000_000_000), page=page)
    assert ok, detail


def test_prose_figure_without_any_scale_word_is_rejected(tmp_path: Path) -> None:
    ok, _detail = _verify(_parse(tmp_path, _PROSE), "$77,673.", value="77673")
    assert not ok


def test_prose_sentence_must_name_the_field(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _PROSE)
    ok, detail = _verify(
        doc,
        "$41.2",
        value="41.2",
        scale=("billion", 1_000_000_000),
        scale_nth=1,
        page=doc.pages[0],
    )
    assert not ok and "not introduced by the name of the field" in detail


def test_sentence_with_two_amounts_and_two_dates_is_rejected(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _PROSE)
    ok, detail = _verify(
        doc,
        "$20.3",
        value="20.3",
        field="cash_equivalents",
        scale=("billion", 1_000_000_000),
        scale_nth=2,
        page=doc.pages[0],
    )
    assert not ok and "several amounts and several dates" in detail


# --- F, G: whole cells ------------------------------------------------------------------------

_CASH_FLOW = (
    "<p>(in millions)</p><table>"
    + _row("", "Three Months Ended September 30, 2026", "Three Months Ended September 30, 2025")
    + _row("Cash and cash equivalents", "( 654 )", "18,000")
    + _row("Cash and cash equivalents, end of period", "72 1,027", "5")
    + "</table>"
)


def test_sign_of_a_cell_cannot_be_dropped(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _CASH_FLOW)
    ok, detail = _millions(doc, "654", "cash_equivalents")
    assert not ok and "Cell mismatch" in detail


def test_citing_a_part_of_a_cell_is_rejected(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _CASH_FLOW)
    ok, detail = _millions(doc, "1,027", "cash_equivalents")
    assert not ok and "Cell mismatch" in detail


def test_numbers_of_two_cells_cannot_be_fused(tmp_path: Path) -> None:
    html = (
        "<p>(in millions)</p><table>"
        + _row("", "Three Months Ended September 30, 2026", "Three Months Ended September 30, 2025")
        + _row("Net sales", "72", "1,027")
        + "</table>"
    )
    doc = _parse(tmp_path, html)
    ok, detail = _verify(
        doc,
        "72 1,027",
        value="721027",
        scale=("(in millions)", 1_000_000),
        page=doc.pages[0],
    )
    assert not ok and "different cells" in detail


# --- H: mixed caption -------------------------------------------------------------------------

_MIXED = (
    "<p>(net income in millions and shares in thousands)</p><table>"
    + _row("", "Three Months Ended September 30, 2026", "Three Months Ended September 30, 2025")
    + _row("Net sales", "$ 109,417", "$ 102,466")
    + _row("Shares used in computing earnings per share", "15,550", "15,700")
    + "</table>"
)


def test_mixed_caption_scales_currency_rows_in_millions(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _MIXED)
    page = doc.pages[0]
    assert _verify(doc, "109,417", scale=("in millions", 1_000_000), page=page)[0]
    ok, detail = _verify(doc, "109,417", scale=("in thousands)", 1_000), page=page)
    assert not ok and "SCALE_UNVERIFIED" in detail


def test_mixed_caption_scales_share_rows_in_thousands(tmp_path: Path) -> None:
    from core_verify.scale import apply_scale_guard

    doc = _parse(tmp_path, _MIXED)
    page = doc.pages[0]

    def candidate(scale: tuple[str, int]) -> FieldCandidate:
        return FieldCandidate(
            field_path="shares",
            value="15550",
            value_type="number",
            scale_factor=scale[1],
            scale_citation=TokenCitation(
                page_num=1, token_ids=_ids(page, scale[0]), source_quote=scale[0]
            ),
            citation=TokenCitation(
                page_num=1, token_ids=_ids(page, "15,550"), source_quote="15,550"
            ),
        )

    safe, rejected = apply_scale_guard(doc, [candidate(("in thousands)", 1_000))], {"shares"})
    assert safe and not rejected
    safe, rejected = apply_scale_guard(doc, [candidate(("in millions", 1_000_000))], {"shares"})
    assert rejected and not safe


# --- I: cover ---------------------------------------------------------------------------------


def test_cover_after_a_long_header_is_still_the_cover(tmp_path: Path) -> None:
    decoy = "<p>Results for the quarterly period ended March 31, 2026 were reported earlier.</p>"
    filler = decoy + "".join(
        f"<p>Header block {i} " + "taxonomy element " * 120 + "</p>" for i in range(5)
    )
    path = tmp_path / "late.html"
    path.write_text(
        f"<html><body>{filler}<hr><p>{_COVER}</p><p>Body text.</p></body></html>",
        encoding="utf-8",
    )
    doc = parse_document(
        path, _DOC_ID, cache_dir=tmp_path / "late-cache", html_page_max_chars=3_000
    )
    cover_page = next(p.page_num for p in doc.pages if "QUARTERLY REPORT" in p.text)
    assert 2 < cover_page <= 15
    period = document_period(doc)
    assert (str(period.end), period.form, period.consistent) == ("2026-09-30", "Q", True)
