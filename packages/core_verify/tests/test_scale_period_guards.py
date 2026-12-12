"""Scale, table-geometry, and period guards on parsed HTML and hand-built pages."""

import time
from pathlib import Path

import pytest

from core_verify import (
    FieldCandidate,
    NormalizedNumeric,
    PageToken,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    TokenCitation,
    VerificationReport,
    parse_document,
    verify_extraction_with_scale_guard,
)
from core_verify.html_split import CARRIED_SCALE_PREFIX
from core_verify.scale import apply_scale_guard, citation_scope
from core_verify.scale_text import find_scale_mentions, is_scale_note
from core_verify.table_headers import is_header_cell, is_header_row

_DOC_ID = "cd" * 32
_FILLER = "".join(
    f"<p>Risk paragraph {i} " + "competition supply chain " * 20 + "</p>" for i in range(30)
)


def _parse(tmp_path: Path, html: str, **kwargs: int) -> ParsedDocument:
    path = tmp_path / "doc.html"
    path.write_text(html, encoding="utf-8")
    return parse_document(path, _DOC_ID, cache_dir=tmp_path / "cache", **kwargs)


def _ids(page: ParsedPage, phrase: str, nth: int = 0) -> list[str]:
    words = [w.strip("(),;") for w in phrase.split()]
    texts = [t.text.strip("(),;") for t in page.tokens]
    hits = [i for i in range(len(texts)) if texts[i : i + len(words)] == words]
    assert len(hits) > nth, f"{phrase!r} not found on page {page.page_num}"
    start = hits[nth]
    return [page.tokens[start + k].token_id for k in range(len(words))]


def _candidate(
    page: ParsedPage,
    value_phrase: str,
    *,
    value: str,
    scale_page: ParsedPage | None = None,
    scale_phrase: str | None = None,
    scale_factor: int = 1,
    path: str = "amount",
) -> FieldCandidate:
    scale_citation = None
    if scale_phrase is not None:
        sp = scale_page or page
        scale_citation = TokenCitation(
            page_num=sp.page_num, token_ids=_ids(sp, scale_phrase), source_quote=scale_phrase
        )
    return FieldCandidate(
        field_path=path,
        value=value,
        value_type="currency",
        currency="USD",
        scale_factor=scale_factor,
        scale_citation=scale_citation,
        citation=TokenCitation(
            page_num=page.page_num, token_ids=_ids(page, value_phrase), source_quote=value_phrase
        ),
    )


def _verify(
    doc: ParsedDocument, cand: FieldCandidate, *, periods: bool = False
) -> tuple[bool, str]:
    report = verify_extraction_with_scale_guard(
        doc,
        [cand],
        scale_field_paths={"amount"},
        period_field_paths={"amount"} if periods else (),
    )
    if report.verified:
        return True, ""
    return False, f"{report.rejected[0].reason_code.value}: {report.rejected[0].reason_detail}"


# --- shared recognizer ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "(in millions, except per share data)",
        "(Millions of U.S. dollars)",
        "Millions of dollars",
        "(in thousands of US dollars)",
        "(000's omitted)",
        "(in 000s)",
        "Amounts in $ millions",
        "In millions of dollars",
        "in USD millions",
    ],
)
def test_recognizer_accepts_declarations(text: str) -> None:
    assert is_scale_note(text)


@pytest.mark.parametrize(
    "text",
    [
        "Shares outstanding in thousands of shares",
        "Weighted average units in millions of units",
        "Revenue grew by millions",
        "x " * 200 + "(in millions)",
    ],
)
def test_recognizer_rejects_non_declarations(text: str) -> None:
    assert not is_scale_note(text)


def test_recognizer_marks_exception_clause_as_secondary() -> None:
    mentions = find_scale_mentions("(in millions, except shares in thousands)")
    assert [(m.factor, m.secondary) for m in mentions] == [
        (1_000_000, False),
        (1_000, True),
    ]


# --- html_split: wrong scale carried onto a table -------------------------------------------

_SHARES_TABLE = (
    "<p>(in millions, except per share data)</p>"
    "<table><tr><th>Item</th><th>2025</th></tr>"
    "<tr><td>Shares (in thousands)</td><td>1,200</td></tr>"
    "<tr><td>Revenue</td><td>482.5</td></tr></table>"
)
_BALANCE = (
    "<h2>CONSOLIDATED BALANCE SHEETS</h2><p>(Millions of U.S. dollars)</p>"
    "<table><tr><th>Item</th><th>2025</th></tr>"
    "<tr><td>Cash and cash equivalents</td><td>77</td></tr></table>"
)


def test_row_label_never_becomes_the_carried_scale(tmp_path: Path) -> None:
    html = f"<html><body>{_SHARES_TABLE}{_FILLER}<hr>{_BALANCE}</body></html>"
    doc = _parse(tmp_path, html, html_page_max_chars=3_000)
    balance = next(p for p in doc.pages if "Cash and cash equivalents" in p.text)
    assert "Shares (in thousands)" not in balance.text
    assert CARRIED_SCALE_PREFIX not in balance.text
    # Thousands cannot be proven from anything on or near the balance sheet table.
    shares_page = next(p for p in doc.pages if "Shares (in thousands)" in p.text)
    wrong = _candidate(
        balance,
        "77",
        value="77",
        scale_page=shares_page,
        scale_phrase="(in thousands)",
        scale_factor=1000,
    )
    ok, detail = _verify(doc, wrong)
    assert not ok and "SCALE_UNVERIFIED" in detail
    right = _candidate(
        balance, "77", value="77", scale_phrase="(Millions of U.S. dollars)", scale_factor=1_000_000
    )
    assert _verify(doc, right)[0]


def test_nearest_preceding_note_is_carried_not_the_last_one_seen(tmp_path: Path) -> None:
    html = (
        "<html><body><p>(in thousands)</p><table><tr><td>Old</td><td>1</td></tr></table>"
        f"{_FILLER}<p>(in millions)</p>{_FILLER}"
        "<table><tr><th>Item</th><th>2025</th></tr><tr><td>Cash</td><td>5</td></tr></table>"
        "</body></html>"
    )
    doc = _parse(tmp_path, html, html_page_max_chars=3_000)
    page = next(p for p in doc.pages if "Cash" in p.text)
    assert "(in millions)" in page.text and "(in thousands)" not in page.text


def test_carried_note_reaches_every_table_without_its_own(tmp_path: Path) -> None:
    tables = "".join(
        f"<table><tr><th>Item</th><th>2025</th></tr><tr><td>Line {i}</td><td>{i}</td></tr></table>"
        f"<p>Narrative between tables {i}.</p>"
        for i in range(3)
    )
    html = f"<html><body><p>(in millions)</p>{_FILLER}<hr>{tables}</body></html>"
    doc = _parse(tmp_path, html, html_page_max_chars=3_000)
    page = next(p for p in doc.pages if "Line 0" in p.text)
    assert page.text.count(CARRIED_SCALE_PREFIX) == 3
    assert len(page.tables) == 3
    for line in ("Line 0", "Line 1", "Line 2"):
        assert page.text.index(CARRIED_SCALE_PREFIX) <= page.text.index(line)


def test_mixed_scale_line_gives_currency_fields_millions(tmp_path: Path) -> None:
    html = (
        "<html><body><p>(in millions, except shares in thousands)</p>"
        "<table><tr><th>Item</th><th>2025</th></tr>"
        "<tr><td>Cash</td><td>77</td></tr></table></body></html>"
    )
    doc = _parse(tmp_path, html)
    page = doc.pages[0]
    millions = _candidate(
        page, "77", value="77", scale_phrase="in millions", scale_factor=1_000_000
    )
    assert _verify(doc, millions)[0]
    thousands = _candidate(page, "77", value="77", scale_phrase="in thousands", scale_factor=1000)
    ok, detail = _verify(doc, thousands)
    assert not ok and "SCALE_UNVERIFIED" in detail


def test_only_nearest_preceding_declaration_counts_among_several(tmp_path: Path) -> None:
    html = (
        "<html><body><p>(in millions)</p>"
        "<table><tr><th>Item</th><th>2025</th></tr>"
        "<tr><td>Cash</td><td>77</td></tr>"
        "<tr><td>Other (in thousands)</td><td>5</td></tr></table></body></html>"
    )
    doc = _parse(tmp_path, html)
    page = doc.pages[0]
    # Cash sits below "(in millions)" and above the "(in thousands)" row label.
    good = _candidate(page, "77", value="77", scale_phrase="in millions", scale_factor=1_000_000)
    assert _verify(doc, good)[0]
    # The row below the "(in thousands)" label is governed by the nearest declaration.
    stale = _candidate(page, "5", value="5", scale_phrase="in millions", scale_factor=1_000_000)
    ok, detail = _verify(doc, stale)
    assert not ok and "SCALE_UNVERIFIED" in detail


# --- exact table spans ----------------------------------------------------------------------

_DOLLAR_TABLE = (
    "<p>(in millions)</p><table>"
    "<tr><th>Item</th><th>2025</th><th>2024</th></tr>"
    "<tr><td>Total revenues</td><td>$</td><td>482.5</td><td>$</td><td>411.2</td></tr>"
    "<tr><td>Total costs</td><td>$</td><td>100.0</td><td>$</td><td>90.0</td></tr>"
    "<tr><td>Total</td><td>$</td><td>582.5</td><td>$</td><td>501.2</td></tr>"
    "<tr><td>Total</td><td>$</td><td>582.5</td><td>$</td><td>501.2</td></tr>"
    "</table>"
)


def _scale_context(doc: ParsedDocument, page_num: int, token_ids: list[str]) -> tuple[str, bool]:
    scope = citation_scope(doc, page_num, token_ids)
    return scope.context, scope.ambiguous


def test_table_with_repeated_cell_text_verifies(tmp_path: Path) -> None:
    doc = _parse(tmp_path, f"<html><body>{_DOLLAR_TABLE}</body></html>")
    page = doc.pages[0]
    cand = _candidate(
        page, "482.5", value="482.5", scale_phrase="in millions", scale_factor=1_000_000
    )
    assert _verify(doc, cand)[0]
    context, ambiguous = _scale_context(doc, 1, cand.citation.token_ids)  # type: ignore[union-attr]
    assert "millions" in context and not ambiguous


def test_layouts_map_every_cell_to_its_own_tokens(tmp_path: Path) -> None:
    long_html = f"<html><body>{_FILLER}{_DOLLAR_TABLE}{_FILLER}{_DOLLAR_TABLE}</body></html>"
    for html, kwargs in (
        (f"<html><body>{_DOLLAR_TABLE}</body></html>", {}),
        (long_html, {"html_page_max_chars": 2_500}),
    ):
        doc = _parse(tmp_path, html, **kwargs)
        checked = 0
        for page in doc.pages:
            assert page.table_layouts is not None
            for table, layout in zip(page.tables, page.table_layouts, strict=True):
                for row, cells in zip(table, layout.cells, strict=True):
                    for text, (lo, hi, _col, _span) in zip(row, cells, strict=True):
                        assert " ".join(t.text for t in page.tokens[lo:hi]) == text
                        checked += 1
        assert checked >= 20


def test_scale_guard_survives_table_pages_after_cache_roundtrip(tmp_path: Path) -> None:
    from core_verify import read_cached_document

    doc = _parse(tmp_path, f"<html><body>{_DOLLAR_TABLE}</body></html>")
    assert doc.cache_path is not None
    again = read_cached_document(Path(doc.cache_path))
    assert again.pages[0].table_layouts == doc.pages[0].table_layouts


# --- missing declaration is not "unscaled" ---------------------------------------------------


def _hand_doc(pages: list[tuple[str, list[list[list[str]]]]]) -> ParsedDocument:
    built = []
    for number, (words, tables) in enumerate(pages, start=1):
        tokens = [
            PageToken(token_id=f"p{number}_t{i:04}", text=w, bbox_norm=(0.1, 0.1, 0.2, 0.2))
            for i, w in enumerate(words.split())
        ]
        built.append(
            ParsedPage(
                page_num=number,
                width_pt=100,
                height_pt=100,
                rotation_applied=0,
                ocr_used=False,
                text=words,
                tokens=tokens,
                tables=tables,
                tokens_sha256="a" * 64,
            )
        )
    return ParsedDocument(
        doc_id=_DOC_ID, mime_type="application/pdf", page_count=len(built), pages=built
    )


def test_undeclared_table_is_not_read_as_unscaled_when_document_declares_scale() -> None:
    doc = _hand_doc(
        [
            ("Amounts in millions Revenue 42", [[["Revenue", "42"]]]),
            ("Segment Employees 55", [[["Segment", "Employees", "55"]]]),
        ]
    )
    page2 = doc.pages[1]
    cand = FieldCandidate(
        field_path="amount",
        value="55",
        value_type="currency",
        citation=TokenCitation(page_num=2, token_ids=["p2_t0002"], source_quote="55"),
    )
    cand = _candidate(page2, "55", value="55")
    safe, rejected = apply_scale_guard(doc, [cand], {"amount"})
    assert not safe and rejected[0].reason_code == ReasonCode.SCALE_UNVERIFIED


def test_explicit_whole_dollar_declaration_keeps_unscaled_value() -> None:
    doc = _hand_doc(
        [
            ("Amounts in millions Revenue 42", [[["Revenue", "42"]]]),
            ("Amounts in dollars Employees 55", [[["Employees", "55"]]]),
        ]
    )
    cand = _candidate(doc.pages[1], "55", value="55")
    safe, rejected = apply_scale_guard(doc, [cand], {"amount"})
    assert safe and not rejected


def test_document_without_any_declaration_still_accepts_unscaled() -> None:
    doc = _hand_doc([("Revenue 42 Employees 55", [[["Revenue", "42", "Employees", "55"]]])])
    cand = _candidate(doc.pages[0], "55", value="55")
    safe, rejected = apply_scale_guard(doc, [cand], {"amount"})
    assert safe and not rejected


def test_sequential_alignment_resolves_pdf_like_page_with_repeated_cells() -> None:
    words = "Amounts in millions Total $ 5 Total $ 6 Count Total 7"
    doc = _hand_doc(
        [(words, [[["Total", "$", "5"], ["Total", "$", "6"]], [["Count", "Total", "7"]]])]
    )
    first, first_ambiguous = _scale_context(doc, 1, ["p1_t0005"])
    last, last_ambiguous = _scale_context(doc, 1, ["p1_t0011"])
    assert "millions" in first and not first_ambiguous
    assert last == "" and not last_ambiguous


# --- period guard ---------------------------------------------------------------------------


def _income(header: str, row: str) -> str:
    return f"<html><body><p>(in millions)</p><table>{header}{row}</table></body></html>"


_YEARS = "<tr><th>Item</th><th>2025</th><th>2024</th></tr>"
_REVENUE = "<tr><td>Total revenues</td><td>$</td><td>482.5</td><td>$</td><td>411.2</td></tr>"


def test_prior_year_column_is_rejected_and_latest_accepted(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _income(_YEARS, _REVENUE))
    page = doc.pages[0]
    latest = _candidate(
        page, "482.5", value="482.5", scale_phrase="in millions", scale_factor=1_000_000
    )
    prior = _candidate(
        page, "411.2", value="411.2", scale_phrase="in millions", scale_factor=1_000_000
    )
    assert _verify(doc, latest, periods=True)[0]
    ok, detail = _verify(doc, prior, periods=True)
    assert not ok and "VALUE_MISMATCH" in detail and "Period mismatch" in detail
    # Without the period guard the prior-year number would have verified.
    assert _verify(doc, prior, periods=False)[0]


def test_oldest_first_layout_accepts_the_last_column(tmp_path: Path) -> None:
    header = "<tr><th>Item</th><th>2023</th><th>2024</th><th>2025</th></tr>"
    row = "<tr><td>Cash</td><td>1</td><td>2</td><td>77</td></tr>"
    doc = _parse(tmp_path, _income(header, row))
    page = doc.pages[0]
    mk = lambda v: _candidate(  # noqa: E731
        page, v, value=v, scale_phrase="in millions", scale_factor=1_000_000
    )
    assert _verify(doc, mk("77"), periods=True)[0]
    assert not _verify(doc, mk("1"), periods=True)[0]


def test_quarterly_column_is_rejected_when_annual_exists(tmp_path: Path) -> None:
    header = (
        '<tr><th></th><th colspan="2">Three Months Ended Dec 31,</th>'
        '<th colspan="2">Year Ended Dec 31,</th></tr>'
        "<tr><th></th><th>2025</th><th>2024</th><th>2025</th><th>2024</th></tr>"
    )
    row = "<tr><td>Revenue</td><td>120</td><td>110</td><td>482</td><td>411</td></tr>"
    doc = _parse(tmp_path, _income(header, row))
    page = doc.pages[0]
    mk = lambda v: _candidate(  # noqa: E731
        page, v, value=v, scale_phrase="in millions", scale_factor=1_000_000
    )
    assert _verify(doc, mk("482"), periods=True)[0]
    ok, detail = _verify(doc, mk("120"), periods=True)
    assert not ok and "quarterly" in detail


def test_headerless_table_has_no_usable_column(tmp_path: Path) -> None:
    row = "<tr><td>Cash</td><td>77</td><td>60</td></tr>"
    doc = _parse(tmp_path, _income("", row))
    page = doc.pages[0]
    mk = lambda v: _candidate(  # noqa: E731
        page, v, value=v, scale_phrase="in millions", scale_factor=1_000_000
    )
    assert not _verify(doc, mk("77"), periods=True)[0]
    assert not _verify(doc, mk("60"), periods=True)[0]


def test_period_guard_ignores_fields_outside_its_paths(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _income(_YEARS, _REVENUE))
    page = doc.pages[0]
    prior = _candidate(
        page,
        "411.2",
        value="411.2",
        scale_phrase="in millions",
        scale_factor=1_000_000,
        path="other",
    )
    report = verify_extraction_with_scale_guard(
        doc, [prior], scale_field_paths={"other"}, period_field_paths={"amount"}
    )
    assert report.verified


# --- header rows on oversized tables --------------------------------------------------------


def test_year_header_rows_are_repeated_on_every_piece(tmp_path: Path) -> None:
    rows = "".join(
        f"<tr><td>Line item number {i}</td><td>{i},000</td><td>9</td></tr>" for i in range(300)
    )
    html = (
        "<html><body><p>(in thousands)</p><table>"
        "<tr><th></th><th colspan='2'>Year ended</th></tr>"
        "<tr><th>Caption</th><th>2025</th><th>2024</th></tr>"
        f"{rows}</table></body></html>"
    )
    doc = _parse(tmp_path, html, html_page_max_chars=3_000)
    assert doc.page_count > 2
    for page in doc.pages:
        assert page.tables[0][0] == ["", "Year ended"]
        assert page.tables[0][1] == ["Caption", "2025", "2024"]
        assert page.table_layouts is not None


# --- performance -----------------------------------------------------------------------------


def test_deeply_nested_markup_splits_in_linear_time(tmp_path: Path) -> None:
    depth = 200
    open_tags = "".join(f"<div><p>level {i} " + "words " * 150 + "</p>" for i in range(depth))
    closing = "</div>" * depth
    html = f"<html><body>{open_tags}<table><tr><td>x</td></tr></table>{closing}</body></html>"
    assert len(html) > 150_000
    started = time.monotonic()
    doc = _parse(tmp_path, html, html_page_max_chars=8_000)
    assert time.monotonic() - started < 2.0
    assert doc.page_count > 1


def test_subpage_count_is_capped(tmp_path: Path) -> None:
    html = "<html><body>" + "".join(f"<p>tiny {i}</p><hr>" for i in range(3_000)) + "</body></html>"
    doc = _parse(tmp_path, html, html_page_max_chars=40)
    assert doc.page_count <= 1_000


# --- values returned already multiplied by the table scale -----------------------------------


def _scaled_report(doc: ParsedDocument, cand: FieldCandidate) -> VerificationReport:
    return verify_extraction_with_scale_guard(
        doc, [cand], scale_field_paths={"amount"}, period_field_paths={"amount"}
    )


_MILLIONS = {"scale_phrase": "in millions", "scale_factor": 1_000_000}
_REVENUE_ROW = "<tr><td>Total revenues</td><td>$</td><td>45,915</td><td>$</td><td>41,000</td></tr>"


def test_prescaled_value_verifies_and_is_stored_like_the_unscaled_answer(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _income(_YEARS, _REVENUE_ROW))
    page = doc.pages[0]
    plain = _scaled_report(doc, _candidate(page, "45,915", value="45915", **_MILLIONS))
    prescaled = _scaled_report(doc, _candidate(page, "45,915", value="45915000000", **_MILLIONS))
    assert plain.verified and prescaled.verified and not prescaled.rejected
    assert prescaled.verified[0] == plain.verified[0]
    stored = prescaled.verified[0]
    assert stored.scale_factor == 1_000_000
    assert isinstance(stored.value_normalized, NormalizedNumeric)
    assert stored.value_normalized.amount_minor_units == 45_915_000_000 * 100
    assert stored.value_normalized.raw_numeric == "45915"
    # The prior-year cell is still caught by the period guard after the same multiplication.
    prior = _scaled_report(doc, _candidate(page, "41,000", value="41000000000", **_MILLIONS))
    assert not prior.verified and "Period mismatch" in prior.rejected[0].reason_detail


def test_prescaled_value_with_decimals_and_currency_symbol(tmp_path: Path) -> None:
    doc = _parse(
        tmp_path,
        _income(_YEARS, "<tr><td>Cash</td><td>$</td><td>584,069</td><td>$</td><td>1</td></tr>"),
    )
    page = doc.pages[0]
    report = _scaled_report(
        doc, _candidate(page, "$ 584,069", value="584069000000.00", **_MILLIONS)
    )
    assert report.verified and report.verified[0].value_raw == "584069"


def test_prescaled_value_is_rejected_when_the_scale_is_not_verified(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _income("", "<tr><td>Cash</td><td>45,915</td></tr>"))
    page = doc.pages[0]
    no_citation = _scaled_report(
        doc, _candidate(page, "45,915", value="45915000000", scale_factor=1_000_000)
    )
    assert not no_citation.verified
    assert no_citation.rejected[0].reason_code == ReasonCode.SCALE_UNVERIFIED
    wrong_scale = _scaled_report(
        doc,
        _candidate(
            page,
            "45,915",
            value="45915000000",
            scale_phrase="in millions",
            scale_factor=1_000,
        ),
    )
    assert not wrong_scale.verified
    unit_scale = _scaled_report(doc, _candidate(page, "45,915", value="45915000000"))
    assert not unit_scale.verified


def test_prescaled_value_must_equal_cell_times_the_declared_scale(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _income("", "<tr><td>Cash</td><td>45,915</td></tr>"))
    page = doc.pages[0]
    for wrong in ("45915000", "459150000000", "45916000000"):
        report = _scaled_report(doc, _candidate(page, "45,915", value=wrong, **_MILLIONS))
        assert not report.verified
        assert report.rejected[0].reason_code == ReasonCode.VALUE_MISMATCH


# --- period headers: split dates, labels in the first column, captions -----------------------

_DATE_HEADERS = (
    '<tr><th></th><th colspan="2">Three Months Ended</th><th colspan="2">Six Months Ended</th></tr>'
    '<tr><th></th><th colspan="2">June 30,</th><th colspan="2">June 30,</th></tr>'
    "<tr><th></th><th>2025</th><th>2026</th><th>2025</th><th>2026</th></tr>"
)
_DATE_ROW = "<tr><td>Revenues</td><td>96</td><td>119</td><td>186</td><td>229</td></tr>"


def _mk(page: ParsedPage, value: str) -> FieldCandidate:
    return _candidate(page, value, value=value, **_MILLIONS)  # type: ignore[arg-type]


def test_month_day_header_row_does_not_hide_the_year_row(tmp_path: Path) -> None:
    for cell in ("June 30,", "Dec. 31,", "September 27, 2025", "Q4 2025", "2025 2024", "FY25"):
        assert is_header_cell(cell), cell
    assert not is_header_cell("96,428")
    assert is_header_row(["", "June 30,", "", "June 30,"])

    doc = _parse(tmp_path, _income(_DATE_HEADERS, _DATE_ROW))
    page = doc.pages[0]
    assert _verify(doc, _mk(page, "119"), periods=True)[0]
    assert _verify(doc, _mk(page, "229"), periods=True)[0]
    ok, detail = _verify(doc, _mk(page, "96"), periods=True)
    assert not ok and "2025" in detail and "2026" in detail


_SEGMENT_HEAD = (
    "<tr><th></th><th>Compute</th><th>Graphics</th><th>Total</th></tr>"
    "<tr><th>Three Months Ended Jul 26, 2026</th><th></th><th></th><th></th></tr>"
)
_SEGMENT_ROW = "<tr><td>Revenue</td><td>88</td><td>7</td><td>95</td></tr>"


def test_period_in_the_first_column_of_a_header_row_covers_every_column(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _income(_SEGMENT_HEAD, _SEGMENT_ROW))
    assert _verify(doc, _mk(doc.pages[0], "95"), periods=True)[0]


def test_single_table_period_older_than_the_page_is_rejected(tmp_path: Path) -> None:
    later = (
        "<table><tr><th>Item</th><th>2027</th><th>2026</th></tr>"
        "<tr><td>Other</td><td>5</td><td>4</td></tr></table>"
    )
    html = (
        "<html><body><p>(in millions)</p>"
        f"<table>{_SEGMENT_HEAD}{_SEGMENT_ROW}</table>{later}</body></html>"
    )
    doc = _parse(tmp_path, html)
    ok, detail = _verify(doc, _mk(doc.pages[0], "95"), periods=True)
    assert not ok and "not the most recent period" in detail


def test_caption_above_a_table_names_its_period(tmp_path: Path) -> None:
    table = (
        "<table><tr><th>Item</th><th>Compute</th><th>Total</th></tr>"
        "<tr><td>Revenue</td><td>88</td><td>95</td></tr></table>"
    )
    html = (
        f"<html><body><p>(in millions)</p><p>Year Ended December 31, 2025</p>{table}</body></html>"
    )
    doc = _parse(tmp_path, html)
    assert _verify(doc, _mk(doc.pages[0], "95"), periods=True)[0]


def test_caption_with_two_years_maps_columns_by_position(tmp_path: Path) -> None:
    table = "<table><tr><td>Revenue</td><td>88</td><td>75</td></tr></table>"
    html = (
        "<html><body><p>(in millions)</p>"
        f"<p>Years Ended December 31, 2025 and 2024</p>{table}</body></html>"
    )
    doc = _parse(tmp_path, html)
    assert _verify(doc, _mk(doc.pages[0], "88"), periods=True)[0]
    assert not _verify(doc, _mk(doc.pages[0], "75"), periods=True)[0]


def test_change_columns_and_missing_periods_still_fail_closed(tmp_path: Path) -> None:
    with_change = (
        "<table><tr><th>Item</th><th>Amount</th><th>% Change</th></tr>"
        "<tr><td>Revenue</td><td>88</td><td>12</td></tr></table>"
    )
    html = (
        "<html><body><p>(in millions)</p>"
        f"<p>Year Ended December 31, 2025</p>{with_change}</body></html>"
    )
    doc = _parse(tmp_path, html)
    ok, detail = _verify(doc, _mk(doc.pages[0], "12"), periods=True)
    assert not ok and "Period mismatch" in detail

    no_period = (
        "<html><body><p>(in millions)</p><p>Overview of the business</p>"
        "<table><tr><th>Item</th><th>A</th><th>B</th></tr>"
        "<tr><td>Revenue</td><td>88</td><td>75</td></tr></table></body></html>"
    )
    doc2 = _parse(tmp_path, no_period)
    assert not _verify(doc2, _mk(doc2.pages[0], "75"), periods=True)[0]


def test_abbreviated_month_with_a_dot_keeps_the_year_of_the_period_phrase() -> None:
    from core_verify.periods import _PERIOD_PHRASE_RE

    assert _PERIOD_PHRASE_RE.findall("Fiscal Year Ended Dec. 31, 2025") == [
        "Fiscal Year Ended Dec. 31, 2025"
    ]
    assert _PERIOD_PHRASE_RE.findall("Years Ended Sept. 27, 2025 and Sept. 28, 2024") == [
        "Ended Sept. 27, 2025 and Sept. 28, 2024"
    ]
    # A sentence end still stops the phrase.
    assert "2019" not in "".join(
        _PERIOD_PHRASE_RE.findall("Results as of today. Revenue grew in 2019.")
    )
