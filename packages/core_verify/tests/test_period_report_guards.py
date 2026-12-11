"""Period guard against the period the report itself covers: dates, lengths, segments, prose.

Fixtures mirror the table shapes of real quarterly and annual reports (balance sheets with two
dates in one year, three- and nine-month columns, regional columns beside a total, stacked
"Three Months Ended ..." rows, header blocks repeated for the prior year) in a few lines each.
"""

from datetime import date
from pathlib import Path

import pytest

from core_verify import (
    FieldCandidate,
    ParsedDocument,
    ParsedPage,
    TokenCitation,
    document_period,
    parse_document,
    verify_extraction_with_scale_guard,
)
from core_verify.period_dates import parse_dates, parse_months
from core_verify.table_headers import is_header_cell

_DOC_ID = "ef" * 32
_Q = "FORM 10-Q QUARTERLY REPORT For the quarterly period ended September 30, 2026"
_K = "FORM 10-K ANNUAL REPORT For the fiscal year ended September 30, 2026"


def _parse(tmp_path: Path, body: str, cover: str = _Q, **kwargs: int) -> ParsedDocument:
    path = tmp_path / "doc.html"
    path.write_text(f"<html><body><p>{cover}</p>{body}</body></html>", encoding="utf-8")
    return parse_document(path, _DOC_ID, cache_dir=tmp_path / "cache", **kwargs)


def _find(doc: ParsedDocument, phrase: str, nth: int = 0) -> tuple[ParsedPage, list[str]]:
    words = phrase.split()
    seen = 0
    for page in doc.pages:
        texts = [t.text for t in page.tokens]
        for i in range(len(texts) - len(words) + 1):
            if texts[i : i + len(words)] == words:
                if seen == nth:
                    return page, [page.tokens[i + k].token_id for k in range(len(words))]
                seen += 1
    raise AssertionError(f"{phrase!r} #{nth} not found")


def _check(
    doc: ParsedDocument,
    phrase: str,
    nth: int = 0,
    *,
    form_type: str | None = None,
    period_end: date | None = None,
) -> tuple[bool, str]:
    page, ids = _find(doc, phrase, nth)
    cand = FieldCandidate(
        field_path="amount",
        value=phrase.split()[-1].lstrip("$").replace(",", ""),
        value_type="number",
        citation=TokenCitation(page_num=page.page_num, token_ids=ids, source_quote=phrase),
    )
    report = verify_extraction_with_scale_guard(
        doc,
        [cand],
        period_field_paths={"amount"},
        document_form_type=form_type,
        document_period_end=period_end,
    )
    if report.verified:
        return True, ""
    return False, report.rejected[0].reason_detail


def _accepts(doc: ParsedDocument, phrase: str, nth: int = 0) -> None:
    ok, detail = _check(doc, phrase, nth)
    assert ok, f"{phrase!r} should verify: {detail}"


def _rejects(doc: ParsedDocument, phrase: str, nth: int = 0, *, why: str = "") -> None:
    ok, detail = _check(doc, phrase, nth)
    assert not ok, f"{phrase!r} should be rejected"
    assert "Period mismatch" in detail and why in detail, detail


# --- cover page and metadata -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("cover", "end", "form"),
    [
        (_Q, date(2026, 9, 30), "Q"),
        (_K, date(2026, 9, 30), "K"),
        ("For the Fiscal Year Ended September 26 , 2026 or", date(2026, 9, 26), "K"),
        ("For the quarterly period ended Oct. 25, 2026", date(2026, 10, 25), "Q"),
    ],
)
def test_cover_page_gives_period_end_and_form(
    tmp_path: Path, cover: str, end: date, form: str
) -> None:
    doc = _parse(tmp_path, "<p>Revenue 1</p>", cover)
    found = document_period(doc)
    assert (found.end, found.form, found.consistent) == (end, form, True)


def test_cover_is_found_after_a_long_hidden_header(tmp_path: Path) -> None:
    hidden = "<div>" + "us-gaap:Revenues 2026-01-01 2026-09-30 " * 3000 + "</div>"
    path = tmp_path / "doc.html"
    path.write_text(f"<html><body>{hidden}<p>{_Q}</p></body></html>", encoding="utf-8")
    doc = parse_document(path, _DOC_ID, cache_dir=tmp_path / "cache")
    assert doc.page_count >= 2
    assert document_period(doc).end == date(2026, 9, 30)


def test_record_and_cover_must_agree(tmp_path: Path) -> None:
    doc = _parse(tmp_path, "<p>x</p>")
    assert document_period(doc, period_end=date(2026, 9, 30), form_type="10-Q").consistent
    assert not document_period(doc, period_end=date(2026, 6, 30)).consistent
    assert not document_period(doc, form_type="10-K").consistent
    table = (
        "<table><tr><th></th><th>September 30, 2026</th></tr>"
        "<tr><td>Cash</td><td>5,001</td></tr></table>"
    )
    doc2 = _parse(tmp_path, table)
    assert _check(doc2, "5,001")[0]
    ok, detail = _check(doc2, "5,001", period_end=date(2026, 6, 30))
    assert not ok and "differs" in detail


def test_period_end_from_the_record_when_the_cover_has_none(tmp_path: Path) -> None:
    (tmp_path / "p").mkdir()
    table = (
        "<table><tr><th></th><th>June 30, 2026</th><th>March 31, 2026</th></tr>"
        "<tr><td>Cash</td><td>5,001</td><td>4,002</td></tr></table>"
    )
    doc = _parse(tmp_path, table, cover="FORM 10-Q")
    # Without a period end the table is judged on its own columns, so the old date passes ...
    assert _check(doc, "5,001")[0]
    # ... but a sentence has nothing to be held against and goes to review.
    prose = _parse(
        tmp_path / "p",
        "<p>Revenue was $7 billion in the second quarter of 2026.</p>",
        cover="FORM 10-Q",
    )
    assert not _check(prose, "$7")[0]
    assert _check(doc, "5,001", form_type="10-Q", period_end=date(2026, 6, 30))[0]
    assert not _check(doc, "4,002", form_type="10-Q", period_end=date(2026, 6, 30))[0]


def test_date_and_duration_parsing() -> None:
    assert [str(d) for d in parse_dates("Oct 25, 2026 and September 26 , 2025")] == [
        "2026-10-25",
        "2025-09-26",
    ]
    assert [str(d) for d in parse_dates("06/30/2026 2026-03-31 Fiscal 2024")] == [
        "2026-06-30",
        "2026-03-31",
        "2024",
    ]
    assert parse_months("Nine Months Ended") == {9}
    assert parse_months("13 weeks ended") == {3}
    assert parse_months("39 Weeks") == {9}
    assert parse_months("Fiscal Year Ended") == {12}
    assert parse_months("Year-over-Year Change") == frozenset()


# --- 1: columns of the same year, different dates --------------------------------------------

_BALANCE = (
    "<table><tr><th></th><th colspan='2'>September 30, 2026</th>"
    "<th colspan='2'>June 30, 2026</th></tr>"
    "<tr><td>Cash and cash equivalents</td><td>$</td><td>20,281</td><td>$</td><td>20,935</td></tr>"
    "</table>"
)


def test_balance_sheet_prior_date_of_the_same_year_is_rejected(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _BALANCE)
    _accepts(doc, "20,281")
    _rejects(doc, "20,935", why="2026-06-30")


def test_balance_sheet_with_abbreviated_dates_and_a_january_column(tmp_path: Path) -> None:
    table = (
        "<table><tr><th></th><th colspan='2'>Oct 25, 2026</th>"
        "<th colspan='2'>Jan 25, 2026</th></tr>"
        "<tr><td>Cash and cash equivalents</td><td>$</td><td>29,089</td><td>$</td>"
        "<td>10,605</td></tr></table>"
    )
    doc = _parse(tmp_path, table, cover="FORM 10-Q For the quarterly period ended October 25, 2026")
    _accepts(doc, "29,089")
    _rejects(doc, "10,605", why="2026-01-25")


def test_table_dates_must_equal_the_report_period_even_when_every_column_is_old(
    tmp_path: Path,
) -> None:
    table = (
        "<table><tr><th></th><th>June 30, 2026</th><th>March 31, 2026</th></tr>"
        "<tr><td>Cash</td><td>5,001</td><td>4,002</td></tr></table>"
    )
    doc = _parse(tmp_path, table)
    _rejects(doc, "5,001", why="report period ends 2026-09-30")


def test_cash_flow_opening_balance_row_is_not_the_period_balance(tmp_path: Path) -> None:
    table = (
        "<table><tr><th></th><th>Three Months Ended September 30, 2026</th></tr>"
        "<tr><td>Cash and cash equivalents, beginning of period</td><td>20,935</td></tr>"
        "<tr><td>Cash and cash equivalents, end of period</td><td>20,281</td></tr></table>"
    )
    doc = _parse(tmp_path, table)
    _rejects(doc, "20,935", why="opening balance")
    _accepts(doc, "20,281")


# --- 2: period length and segment columns ----------------------------------------------------

_DURATIONS = (
    "<table><tr><th></th><th colspan='2'>Three Months Ended</th>"
    "<th colspan='2'>Nine Months Ended</th></tr>"
    "<tr><th></th><th colspan='2'>September 30,</th><th colspan='2'>September 30,</th></tr>"
    "<tr><th></th><th>2025</th><th>2026</th><th>2025</th><th>2026</th></tr>"
    "<tr><td>Revenues</td><td>102,346</td><td>127,577</td><td>289,007</td><td>357,269</td></tr>"
    "</table>"
)


def test_nine_month_column_is_not_the_quarter(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _DURATIONS)
    _accepts(doc, "127,577")
    _rejects(doc, "357,269", why="9 months")
    _rejects(doc, "289,007", why="2025")
    _rejects(doc, "102,346", why="2025")


def test_annual_report_wants_the_year_not_a_quarter(tmp_path: Path) -> None:
    table = (
        "<table><tr><th></th><th colspan='2'>Three Months Ended</th>"
        "<th colspan='2'>Year Ended</th></tr>"
        "<tr><th></th><th colspan='4'>September 30, 2026</th></tr>"
        "<tr><td>Revenues</td><td>91</td><td>0</td><td>357</td><td>1</td></tr></table>"
    )
    doc = _parse(tmp_path, table, cover=_K)
    _accepts(doc, "357")
    _rejects(doc, "91", why="3 months")


def test_weeks_are_months(tmp_path: Path) -> None:
    table = (
        "<table><tr><th></th><th>13 Weeks Ended September 30, 2026</th>"
        "<th>39 Weeks Ended September 30, 2026</th></tr>"
        "<tr><td>Revenues</td><td>127</td><td>357</td></tr></table>"
    )
    doc = _parse(tmp_path, table)
    _accepts(doc, "127")
    _rejects(doc, "357", why="9 months")


_SEGMENTS = (
    "<table><tr><th></th><th colspan='3'>2026</th></tr>"
    "<tr><th></th><th>Americas</th><th>Europe</th><th>Total</th></tr>"
    "<tr><td>Net sales</td><td>$</td><td>198,083</td><td>$</td><td>127,604</td><td>$</td>"
    "<td>478,834</td></tr></table>"
)


def test_segment_columns_are_rejected_in_favour_of_the_total(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _SEGMENTS, cover=_K)
    _accepts(doc, "478,834")
    _rejects(doc, "198,083", why="segment")
    _rejects(doc, "127,604", why="segment")


def test_a_segment_table_without_a_total_column_is_rejected(tmp_path: Path) -> None:
    table = (
        "<table><tr><th></th><th>Americas</th><th>Europe</th></tr>"
        "<tr><td>Net sales</td><td>198,083</td><td>127,604</td></tr></table>"
    )
    doc = _parse(tmp_path, f"<p>Year ended September 30, 2026</p>{table}", cover=_K)
    _rejects(doc, "198,083", why="segment")


def test_fair_value_levels_are_not_the_total(tmp_path: Path) -> None:
    table = (
        "<table><tr><th></th><th colspan='3'>As of September 30, 2026</th></tr>"
        "<tr><th></th><th>Quoted Prices (Level 1)</th><th>Observable Inputs (Level 2)</th>"
        "<th>Total</th></tr>"
        "<tr><td>Total cash and cash equivalents</td><td>13,810</td><td>26,829</td>"
        "<td>56,334</td></tr></table>"
    )
    doc = _parse(tmp_path, table)
    _accepts(doc, "56,334")
    _rejects(doc, "13,810", why="segment")


# --- 3: tables of one old period ---------------------------------------------------------------


def test_single_period_table_of_an_earlier_date_is_rejected(tmp_path: Path) -> None:
    old = (
        "<table><tr><th></th><th>As of December 31, 2025</th></tr>"
        "<tr><td>Total cash and cash equivalents</td><td>30,708</td></tr></table>"
    )
    new = (
        "<table><tr><th></th><th>As of September 30, 2026</th></tr>"
        "<tr><td>Total cash and cash equivalents</td><td>56,334</td></tr></table>"
    )
    doc = _parse(tmp_path, old + new)
    _rejects(doc, "30,708", why="2025-12-31")
    _accepts(doc, "56,334")


def test_first_value_column_of_a_table_captioned_with_an_old_date_is_rejected(
    tmp_path: Path,
) -> None:
    table = "<table><tr><td>Cash</td><td>77</td><td>60</td></tr></table>"
    old = _parse(tmp_path, f"<p>As of December 31, 2025</p>{table}")
    _rejects(old, "77", why="2025-12-31")
    new = _parse(tmp_path, f"<p>As of September 30, 2026</p>{table}")
    _accepts(new, "77")


def test_headerless_table_without_any_period_keeps_the_first_column(tmp_path: Path) -> None:
    far = "<p>" + "Overview of the business and its markets. " * 20 + "</p>"
    doc = _parse(tmp_path, far + "<table><tr><td>Cash</td><td>77</td><td>60</td></tr></table>")
    _accepts(doc, "77")
    assert not _check(doc, "60")[0]


# --- 4: stacked period rows ------------------------------------------------------------------

_STACKED_HEAD = (
    "<tr><th></th><th>Compute &amp; Networking</th><th>Graphics</th><th>Total</th></tr>"
    "<tr><th></th><th colspan='3'>(In millions)</th></tr>"
)
_STACKED_BODY = (
    "<tr><td>Three Months Ended September 30, 2026</td><td></td><td></td><td></td></tr>"
    "<tr><td>Revenue</td><td>105,970</td><td>9,874</td><td>115,844</td></tr>"
    "<tr><td>Operating income</td><td>75,336</td><td>5,336</td><td>80,672</td></tr>"
    "<tr><td>Three Months Ended September 30, 2025</td><td></td><td></td><td></td></tr>"
    "<tr><td>Revenue</td><td>50,908</td><td>6,098</td><td>57,006</td></tr>"
    "<tr><td>Operating income</td><td>30,000</td><td>3,000</td><td>38,267</td></tr>"
)


def test_value_under_a_prior_period_section_row_is_rejected(tmp_path: Path) -> None:
    doc = _parse(tmp_path, f"<table>{_STACKED_HEAD}{_STACKED_BODY}</table>")
    _accepts(doc, "115,844")
    _accepts(doc, "80,672")
    _rejects(doc, "57,006", why="2025-09-30")
    _rejects(doc, "38,267", why="2025-09-30")
    _rejects(doc, "105,970", why="segment")


def test_stacked_sections_survive_splitting_the_table(tmp_path: Path) -> None:
    filler = "".join(
        f"<tr><td>Other segment item {i}</td><td>{i},100</td><td>{i},200</td><td>{i},300</td></tr>"
        for i in range(1, 60)
    )
    body = (
        "<tr><td>Three Months Ended September 30, 2026</td><td></td><td></td><td></td></tr>"
        f"<tr><td>Revenue</td><td>105,970</td><td>9,874</td><td>115,844</td></tr>{filler}"
        "<tr><td>Three Months Ended September 30, 2025</td><td></td><td></td><td></td></tr>"
        f"<tr><td>Revenue</td><td>50,908</td><td>6,098</td><td>57,006</td></tr>{filler}"
    )
    html = f"<table>{_STACKED_HEAD}{body}</table>"
    whole = _parse(tmp_path, html, html_page_max_chars=10**9)
    (tmp_path / "s").mkdir()
    split = _parse(tmp_path / "s", html, html_page_max_chars=2_500)
    assert split.page_count > 2
    for doc in (whole, split):
        _accepts(doc, "115,844")
        _rejects(doc, "57,006", why="2025-09-30")


_TWO_BLOCKS = (
    "<table><tr><th></th><th colspan='3'>Three Months Ended September 30, 2026</th></tr>"
    "<tr><th></th><th>Americas</th><th>Europe</th><th>Total</th></tr>"
    "<tr><td>Net sales</td><td>41</td><td>24</td><td>109</td></tr>"
    "<tr><td>Operating income</td><td>21</td><td>13</td><td>35</td></tr>"
    "<tr><th></th><th colspan='3'>Three Months Ended September 30, 2025</th></tr>"
    "<tr><th></th><th>Americas</th><th>Europe</th><th>Total</th></tr>"
    "<tr><td>Net sales</td><td>38</td><td>22</td><td>94</td></tr>"
    "<tr><td>Operating income</td><td>16</td><td>10</td><td>28</td></tr></table>"
)


def test_prior_year_header_block_under_the_current_one_is_rejected(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _TWO_BLOCKS)
    _accepts(doc, "109")
    _accepts(doc, "35")
    _rejects(doc, "94", why="2025-09-30")
    _rejects(doc, "28", why="2025-09-30")


def test_prior_year_header_block_survives_splitting(tmp_path: Path) -> None:
    filler = "".join(
        f"<tr><td>Other item {i}</td><td>{i},1</td><td>{i},2</td><td>{i},3</td></tr>"
        for i in range(1, 70)
    )
    html = _TWO_BLOCKS.replace(
        "<tr><td>Operating income</td><td>21</td>",
        filler + "<tr><td>Operating income</td><td>21</td>",
    ).replace(
        "<tr><td>Net sales</td><td>38</td>",
        filler + "<tr><td>Net sales</td><td>38</td>",
    )
    split = _parse(tmp_path, html, html_page_max_chars=2_000)
    assert split.page_count > 2
    _accepts(split, "109")
    _rejects(split, "94", why="2025-09-30")


# --- 9: text outside tables ------------------------------------------------------------------


def test_prose_citation_needs_a_matching_period_phrase(tmp_path: Path) -> None:
    prose = (
        "<p>Revenue was $127.6 billion for the three months ended September 30, 2026.</p>"
        "<p>Revenue was $357.3 billion for the nine months ended September 30, 2026.</p>"
        "<p>Revenue was $102.3 billion for the three months ended September 30, 2025.</p>"
        "<p>Revenue was $99.9 billion.</p>"
    )
    doc = _parse(tmp_path, prose)
    _accepts(doc, "$127.6")
    _rejects(doc, "$357.3", why="9 months")
    _rejects(doc, "$102.3", why="2025-09-30")
    _rejects(doc, "$99.9", why="no period phrase")


def test_text_of_a_document_without_a_periodic_report_period_is_not_judged(tmp_path: Path) -> None:
    doc = _parse(tmp_path, "<p>Quarterly Revenue: $128,450,000.00</p>", cover="FORM 8-K EXHIBIT")
    _accepts(doc, "$128,450,000.00")


# --- header cells ----------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["8 years", "6 years", "1-3 years", "over 5 years", "12 months"])
def test_durations_without_a_date_are_values_not_headers(text: str) -> None:
    assert not is_header_cell(text)


@pytest.mark.parametrize(
    "text",
    [
        "Twelve Months Ended December 31, 2025",
        "52 Weeks Ended",
        "Year Ended",
        "Quoted Prices (Level 1)",
        "Fiscal 2026",
    ],
)
def test_period_labels_stay_header_cells(text: str) -> None:
    assert is_header_cell(text)
