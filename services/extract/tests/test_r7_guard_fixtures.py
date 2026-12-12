"""Wrong values that used to verify, and true values that must keep verifying.

Each case is a small statement, note or sentence cut from the shapes a reviewer built around
the label, period, segment, scale, currency and hidden-content guards. A harness cites every
number of a document for each of the three money fields, with every scale declaration near it,
and reports what verifies, so a case reads "nothing verifies" or "this value verifies".
"""

import re
from pathlib import Path

import pytest

from core_verify import (
    GUARD_VERSION,
    FieldCandidate,
    TokenCitation,
    parse_document,
    verify_extraction_with_scale_guard,
)
from core_verify.scale import citation_scope
from core_verify.scale_text import find_scale_mentions, has_unclassified_scale_word
from extract.doc_types.sec_filing import SEC_FILING_DOC_TYPE

_FIELDS = ("total_revenue", "operating_income", "cash_equivalents")
_TOTALS = {"total_revenue", "operating_income"}
_NUM = re.compile(r"^\(?\$?\s*\(?[\d,]+(\.\d+)?\)?$")
_PROSE_NUM = re.compile(r"^\$?\(?\d[\d,]*(\.\d+)?\)?$")
_FILLER = (
    "<p>"
    + " ".join(["Our business is described in the sections that follow this overview."] * 12)
    + "</p>"
)
_SCALE_WORD = re.compile(r"^(thousand|million|billion)s?[.,;:)]*$", re.IGNORECASE)
_WORD_FACTOR = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}


def _cover(form: str, end: str) -> str:
    if form == "10-K":
        period = f"ANNUAL REPORT For the fiscal year ended {end}"
    else:
        period = f"QUARTERLY REPORT For the quarterly period ended {end}"
    return (
        f"<html><body><p>UNITED STATES SECURITIES AND EXCHANGE COMMISSION FORM {form}</p>"
        f"<p>{period}</p><p>Commission file number 001-00000 ACME CORP</p>"
    )


def _verify(doc, cand: FieldCandidate, form: str):  # type: ignore[no-untyped-def]
    return verify_extraction_with_scale_guard(
        doc,
        [cand],
        locale_hint="en_US",
        scale_field_paths=set(_FIELDS),
        period_field_paths=set(_FIELDS),
        total_field_paths=_TOTALS,
        document_form_type=form,
        field_labels=SEC_FILING_DOC_TYPE.field_labels(),
    )


def verified(
    tmp_path: Path,
    body: str,
    *,
    form: str = "10-K",
    end: str = "December 31, 2025",
    currency: str = "USD",
    negative: bool = False,
) -> set[tuple[str, str]]:
    """(field, cell or figure text) of every citation that verifies, with its scale or none."""
    path = tmp_path / "d.html"
    path.write_text(_cover(form, end) + _FILLER + body + "</body></html>", encoding="utf-8")
    doc = parse_document(path, "ab" * 32, cache_dir=tmp_path / "cache")
    found: set[tuple[str, str]] = set()
    for page in doc.pages:
        layouts = page.table_layouts or []
        in_table: set[int] = set()
        for layout in layouts:
            in_table.update(range(layout.start, layout.end))
        for t, layout in enumerate(layouts):
            for r, row in enumerate(page.tables[t]):
                for c, cell in enumerate(row):
                    if c == 0 or not _NUM.match(cell.strip()):
                        continue
                    lo, hi, _col, _span = layout.cells[r][c]
                    toks = page.tokens[lo:hi]
                    ids = [x.token_id for x in toks]
                    scope = citation_scope(doc, page.page_num, ids)
                    options: list[tuple[int, list[str] | None]] = [(1, None)]
                    options += [(d.factor, sorted(d.ids)) for d in scope.declarations]
                    text = re.sub(r"[$\s()]", "", " ".join(x.text for x in toks))
                    if negative and "(" in cell:
                        text = "-" + text
                    for field in _FIELDS:
                        for factor, sids in options:
                            sc = None
                            if sids:
                                quote = " ".join(x.text for x in page.tokens if x.token_id in sids)
                                sc = TokenCitation(
                                    page_num=page.page_num, token_ids=sids, source_quote=quote
                                )
                            cand = FieldCandidate(
                                field_path=field,
                                value=text,
                                value_type="currency",
                                currency=currency,
                                scale_factor=factor,
                                scale_citation=sc,
                                citation=TokenCitation(
                                    page_num=page.page_num,
                                    token_ids=ids,
                                    source_quote=" ".join(x.text for x in toks),
                                ),
                            )
                            if _verify(doc, cand, form).verified:
                                found.add((field, cell.strip()))
        for i, tok in enumerate(page.tokens):
            if i in in_table or not _PROSE_NUM.match(tok.text) or i + 1 >= len(page.tokens):
                continue
            word = _SCALE_WORD.match(page.tokens[i + 1].text)
            if word is None:
                continue
            factor = _WORD_FACTOR[word.group(1).casefold()]
            ids = [tok.token_id, page.tokens[i + 1].token_id]
            quote = tok.text
            for field in _FIELDS:
                cand = FieldCandidate(
                    field_path=field,
                    value=tok.text.lstrip("$").replace(",", ""),
                    value_type="currency",
                    currency=currency,
                    scale_factor=factor,
                    scale_citation=TokenCitation(
                        page_num=page.page_num,
                        token_ids=ids[1:],
                        source_quote=page.tokens[i + 1].text,
                    ),
                    citation=TokenCitation(
                        page_num=page.page_num, token_ids=ids[:1], source_quote=quote
                    ),
                )
                if _verify(doc, cand, form).verified:
                    found.add((field, tok.text))
    return found


def _table(
    rows: list[tuple[str, ...]],
    cols: tuple[str, ...],
    caption: str = "(in millions)",
    stack: tuple[str, ...] | None = None,
) -> str:
    head = "<tr><td></td>" + "".join(f"<td>{c}</td>" for c in cols) + "</tr>"
    if stack:
        head += "<tr><td></td>" + "".join(f"<td>{c}</td>" for c in stack) + "</tr>"
    body = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"<p>{caption}</p><table>{head}{body}</table>"


_YEARS = ("Year Ended December 31, 2025", "Year Ended December 31, 2024")
_R = [("Revenues", "1,000", "900"), ("Operating income", "200", "180")]


def _same(cols: tuple[str, ...], rows: list[tuple[str, ...]] = _R, **kw: object) -> str:
    return _table(rows, cols, **kw)  # type: ignore[arg-type]


# --- should be rejected: nothing at all may verify ---------------------------------------------

# Sentences about the period of the report; what they say about the figure is what is wrong.
_PROSE = {
    "p_bare_no_copula": "Net sales $42 million",
    "p_colon": "Total revenue: 999,999 million",
    "p_dollar_apart": "Revenues $ 12 billion",
    "p_increase": "Total net sales increased $4.2 billion during 2025 compared to 2024",
    "p_increase_to": "Operating income increased $1.1 billion to $5.0 billion",
    "p_lower": "Revenue was $50 million lower than expected",
    "p_cloud": "Cloud revenue was $12 billion",
    "p_europe": "Revenue from Europe was $12 billion",
    "p_nongaap": "Non-GAAP operating income was $6 billion",
    "p_proforma": "Pro forma revenue was $11 billion",
    "p_related": "Revenue was $11 million from related parties",
    "p_expected": "Revenue of $2.5 billion is expected over the term of the contract",
    "p_pledged": "Cash and cash equivalents of $2 million were pledged",
    "p_held": "Cash and cash equivalents held outside the U.S. were $5 billion",
    "p_recognized": "Net sales of $9 billion were recognized at a point in time",
    "p_cash_down": "Cash and cash equivalents decreased $2 billion",
}
_PROSE_OTHER = {
    "p_deferred": "<p>Revenue of $5 million was deferred as of December 31, 2025.</p>",
    "p_old_year": "<p>Revenue was $10 billion in 2019.</p>",
    "p_other_period": "<p>Revenue was $10 billion for the year ended December 31, 2019.</p>",
}


_REJECT_10K = {
    **{k: f"<p>{v} for the year ended December 31, 2025.</p>" for k, v in _PROSE.items()},
    **_PROSE_OTHER,
    # 1: prose that is not the plain figure of the period
    # 2: columns without a period of their own, quarters and running totals
    "undated_third_column": _same(_YEARS, [("Revenues", "1,000", "900", "800")]),
    "quarters_in_annual": _same(
        ("Q4", "Q3", "Q2", "Q1"),
        [("Revenues", "260", "250", "245", "245")],
        caption="Quarterly financial data (unaudited) (in millions)",
    ),
    "first_quarter_columns": _same(
        ("First Quarter", "Second Quarter"),
        caption="Fiscal 2025 quarterly results (in millions)",
    ),
    "cumulative": _same(("Cumulative since inception",), caption="(in millions)"),
    "no_period_header": _same(("Item", "Amount"), caption="(in millions)"),
    "less_than_a_year": _same(("Less than 1 year", "1-3 years", "Thereafter")),
    # 3: blocks and columns of something narrower than the whole
    "cloud_block": _same(
        _YEARS, [("Cloud", "", ""), ("Revenues", "500", "400"), ("Operating income", "100", "90")]
    ),
    "cloud_block_colon": _same(
        _YEARS, [("Cloud:", "", ""), ("Revenues", "500", "400"), ("Operating income", "100", "90")]
    ),
    "segment_named_columns": _same(("Cloud 2025", "Devices 2025"), [("Revenues", "500", "400")]),
    "same_label_twice": _same(_YEARS, [("Revenues", "400", "380"), ("Revenues", "600", "520")]),
    # 4: columns that are shares or changes without a percent sign
    "percent_column": _same(
        ("2025", "2024", "Percent of revenue"), [("Revenues", "1,000", "900", "100")]
    ),
    "margin_column": _same(("2025 Margin",), [("Operating income", "20")]),
    "change_column": _same(("2025", "2024", "Change"), [("Revenues", "1,000", "900", "100")]),
    # 5: reconciliations, adjusted and entity tables
    "nongaap_caption": _same(
        _YEARS, caption="Reconciliation of GAAP to non-GAAP measures (in millions)"
    ),
    "proforma_caption": _same(_YEARS, caption="Unaudited pro forma information (in millions)"),
    "proforma_column": _same(("2025 Pro forma", "2024 Pro forma")),
    "adjusted_column": _same(("2025 Adjusted", "2024 Adjusted")),
    "previously_reported": _same(("2025 As Previously Reported", "2025 As Adjusted")),
    "restated_columns": _same(("2025 As Restated", "2024 As Restated")),
    "parent_only": _same(
        _YEARS,
        caption="Condensed financial information of registrant (parent company only) (in millions)",
    ),
    "guarantor": _same(
        _YEARS, caption="Condensed consolidating information - Guarantor subsidiaries (in millions)"
    ),
    "discontinued": _same(_YEARS, caption="Discontinued operations (in millions)"),
    "related_party": _same(_YEARS, caption="Related party transactions (in millions)"),
    "acquiree": _same(_YEARS, caption="Results of the acquiree included (in millions)"),
    # 6: bare totals
    "total_of_a_subset": (
        "<p>Revenue by type of customer, excluding the Government division (in millions)</p>"
        "<table><tr><td></td><td>2025</td><td>2024</td></tr>"
        "<tr><td>Retail</td><td>700</td><td>600</td></tr>"
        "<tr><td>Total</td><td>700</td><td>600</td></tr></table>"
    ),
    "total_of_obligations": (
        "<p>Remaining performance obligations related to revenue (in millions)</p>"
        "<table><tr><td></td><td>Year Ended December 31, 2025</td></tr>"
        "<tr><td>Within 1 year</td><td>700</td></tr><tr><td>Total</td><td>1,700</td></tr></table>"
    ),
    "total_of_deferred": (
        "<p>Changes in contract liabilities: deferred revenue (in millions)</p>"
        "<table><tr><td></td><td>Year Ended December 31, 2025</td></tr>"
        "<tr><td>Beginning</td><td>700</td></tr><tr><td>Total</td><td>1,700</td></tr></table>"
    ),
    "total_of_a_note_that_mentions_the_statement": (
        "<p>Our Condensed Consolidated Statements of Income include stock-based compensation "
        "expense as follows: (in millions)</p>"
        "<table><tr><td></td><td>Year Ended December 31, 2025</td></tr>"
        "<tr><td>Cost of revenue</td><td>71</td></tr>"
        "<tr><td>Total</td><td>2,088</td></tr></table>"
    ),
    "two_totals_under_one_heading": (
        "<p>(in millions)</p><table><tr><td></td><td>Year Ended December 31, 2025</td></tr>"
        "<tr><td>Revenues:</td><td></td></tr><tr><td>Product</td><td>700</td></tr>"
        "<tr><td>Total</td><td>700</td></tr><tr><td>Revenues:</td><td></td></tr>"
        "<tr><td>Services</td><td>300</td></tr><tr><td>Total</td><td>300</td></tr></table>"
    ),
    # 7: hidden content
    "display_none": (
        '<p>(in millions)</p><div style="display:none">'
        + _same(_YEARS[:1], [("Total revenues", "999,999")], caption="")
        + "</div>"
    ),
    "visibility_hidden": (
        '<p>(in millions)</p><div style="visibility:hidden">'
        + _same(_YEARS[:1], [("Total revenues", "999,999")], caption="")
        + "</div>"
    ),
    "hidden_attribute": (
        "<p>(in millions)</p><div hidden>"
        + _same(_YEARS[:1], [("Total revenues", "999,999")], caption="")
        + "</div>"
    ),
    "font_size_zero": (
        '<p>(in millions)</p><div style="font-size:0">'
        + _same(_YEARS[:1], [("Total revenues", "999,999")], caption="")
        + "</div>"
    ),
    "off_screen": (
        '<p>(in millions)</p><div style="position:absolute;left:-9999px">'
        + _same(_YEARS[:1], [("Total revenues", "999,999")], caption="")
        + "</div>"
    ),
    "white_on_white": (
        '<p>(in millions)</p><div style="color:#ffffff">'
        + _same(_YEARS[:1], [("Total revenues", "999,999")], caption="")
        + "</div>"
    ),
    "inline_header": (
        "<p>(in millions)</p><ix:header><ix:hidden>"
        + _same(_YEARS[:1], [("Total revenues", "999,999")], caption="")
        + "</ix:hidden></ix:header>"
    ),
    "aria_hidden_sr_only": (
        '<p>(in millions)</p><div aria-hidden="true" class="sr-only">'
        + _same(_YEARS[:1], [("Total revenues", "999,999")], caption="")
        + "</div>"
    ),
    # 9: a scale word nobody could read
    "unreadable_scale": _same(_YEARS, caption="(in half-millions)"),
}


# Cases whose first column is a true period: only the columns after it are wrong.
_FIRST_COLUMN_STAYS = {"undated_third_column", "percent_column", "change_column"}


@pytest.mark.parametrize("name", sorted(_REJECT_10K))
def test_wrong_values_do_not_verify(tmp_path: Path, name: str) -> None:
    expected = {("total_revenue", "1,000")} if name in _FIRST_COLUMN_STAYS else set()
    assert verified(tmp_path, _REJECT_10K[name]) == expected


def test_pre_elimination_row_is_rejected_and_the_row_after_it_verifies(tmp_path: Path) -> None:
    body = _same(
        _YEARS,
        [
            ("Revenues", "1,000", "900"),
            ("Eliminations", "(50)", "(40)"),
            ("Revenues", "950", "860"),
        ],
    )
    assert verified(tmp_path, body) == {("total_revenue", "950")}


def test_euro_tables_do_not_verify_as_dollars(tmp_path: Path) -> None:
    body = _same(_YEARS, [("Revenues", "1,000", "900")], caption="(in thousands of euros)")
    assert verified(tmp_path, body) == set()
    symbol = (
        "<p>(in thousands)</p><table><tr><td></td><td>Year Ended December 31, 2025</td></tr>"
        "<tr><td>Revenues</td><td>€</td><td>1,000</td></tr></table>"
    )
    assert verified(tmp_path, symbol) == set()
    assert verified(tmp_path, symbol, currency="EUR") == {("total_revenue", "1,000")}


def test_quarterly_table_in_a_10k_is_rejected_with_dates(tmp_path: Path) -> None:
    body = _same(
        ("Three Months Ended December 31, 2025", "Three Months Ended December 31, 2024"),
        caption="Quarterly results (unaudited) (in millions)",
    )
    assert verified(tmp_path, body) == set()


# --- should verify: true labels, true values ---------------------------------------------------

_STATEMENT = _same(_YEARS, [("Total revenues", "1,000", "900"), ("Operating income", "200", "180")])


def test_a_plain_statement_verifies(tmp_path: Path) -> None:
    got = verified(tmp_path, _STATEMENT)
    assert {("total_revenue", "1,000"), ("operating_income", "200")} <= got
    assert not any(v in {"900", "180"} for _f, v in got)


@pytest.mark.parametrize(
    "label",
    [
        "Revenues, net",
        "Revenue, net",
        "Total revenue, net",
        "Net sales and other operating revenue",
        "Total operating revenues",
        "Operating revenues",
        "Revenues from contracts with customers",
        "Total revenues and other income",
        "Net sales¹",
        "Revenues (a)",
        "Net revenues*",
        "Total net revenues (Note 3)",
    ],
)
def test_revenue_labels_of_real_statements_verify(tmp_path: Path, label: str) -> None:
    body = _same(_YEARS, [(label, "1,000", "900")])
    assert ("total_revenue", "1,000") in verified(tmp_path, body)


@pytest.mark.parametrize(
    "label",
    [
        "Income (loss) from operations",
        "(Loss) income from operations",
        "Operating (loss) income",
        "Operating loss",
        "Loss from operations",
        "Operating income (loss)",
    ],
)
def test_operating_labels_take_their_sign_from_the_cell(tmp_path: Path, label: str) -> None:
    body = _same(_YEARS, [(label, "(50)", "(40)")])
    assert verified(tmp_path, body) == set()  # the sign cannot be dropped
    assert ("operating_income", "(50)") in verified(tmp_path, body, negative=True)


@pytest.mark.parametrize(
    "label",
    [
        "Cash & cash equivalents",
        "Cash and cash equivalents (Note 4)",
        "Cash and cash equivalents at the end of the period",
        "Cash and cash equivalents \u2013 end of period",
        "Cash and cash equivalents, ending balance",
    ],
)
def test_cash_labels_of_real_statements_verify(tmp_path: Path, label: str) -> None:
    body = _same(
        ("December 31, 2025", "December 31, 2024"),
        [(label, "55", "44")],
        caption="CONSOLIDATED BALANCE SHEETS (in millions)",
    )
    assert ("cash_equivalents", "55") in verified(tmp_path, body)


def test_total_under_the_heading_that_names_the_measure_verifies(tmp_path: Path) -> None:
    body = (
        "<p>CONSOLIDATED STATEMENTS OF OPERATIONS (in millions)</p><table>"
        "<tr><td></td><td>Year Ended December 31, 2025</td></tr>"
        "<tr><td>Revenues:</td><td></td></tr><tr><td>Product</td><td>700</td></tr>"
        "<tr><td>Service</td><td>300</td></tr><tr><td>Total</td><td>1,000</td></tr></table>"
    )
    assert ("total_revenue", "1,000") in verified(tmp_path, body)


def test_bare_total_named_by_the_statement_caption_verifies(tmp_path: Path) -> None:
    body = (
        "<p>CONSOLIDATED STATEMENTS OF OPERATIONS (in millions)</p><table>"
        "<tr><td></td><td>Year Ended December 31, 2025</td></tr>"
        "<tr><td>Product</td><td>700</td></tr><tr><td>Service</td><td>300</td></tr>"
        "<tr><td>Total</td><td>1,000</td></tr></table>"
    )
    assert ("total_revenue", "1,000") in verified(tmp_path, body)


def test_statement_sections_do_not_count_as_blocks(tmp_path: Path) -> None:
    body = (
        "<p>CONSOLIDATED STATEMENTS OF OPERATIONS (in millions)</p><table>"
        "<tr><td></td><td>Year Ended December 31, 2025</td></tr>"
        "<tr><td>Revenues:</td><td></td></tr><tr><td>Net sales</td><td>1,000</td></tr>"
        "<tr><td>Costs and expenses:</td><td></td></tr><tr><td>Cost of sales</td><td>600</td></tr>"
        "<tr><td>Total costs and expenses</td><td>800</td></tr>"
        "<tr><td>Operating income</td><td>200</td></tr></table>"
    )
    assert {("total_revenue", "1,000"), ("operating_income", "200")} <= verified(tmp_path, body)


@pytest.mark.parametrize(
    ("sentence", "form", "end", "field"),
    [
        (
            "Revenue for the year ended December 31, 2025 was $1.5 billion.",
            "10-K",
            "December 31, 2025",
            "total_revenue",
        ),
        (
            "Net sales were $12.4 million for the three months ended September 30, 2025.",
            "10-Q",
            "September 30, 2025",
            "total_revenue",
        ),
        (
            "Cash and cash equivalents were $5 billion as of December 31, 2025.",
            "10-K",
            "December 31, 2025",
            "cash_equivalents",
        ),
        (
            "Total revenues of $2.5 billion for the year ended December 31, 2025 were reported.",
            "10-K",
            "December 31, 2025",
            "total_revenue",
        ),
    ],
)
def test_the_plain_sentence_of_the_period_verifies(
    tmp_path: Path, sentence: str, form: str, end: str, field: str
) -> None:
    got = verified(tmp_path, f"<p>{sentence}</p>", form=form, end=end)
    assert any(f == field for f, _v in got), got


def test_ten_q_columns_of_the_quarter_verify(tmp_path: Path) -> None:
    body = _same(
        (
            "Three Months Ended September 30, 2025",
            "Three Months Ended September 30, 2024",
            "Nine Months Ended September 30, 2025",
        ),
        [("Revenues", "100", "90", "300")],
    )
    got = verified(tmp_path, body, form="10-Q", end="September 30, 2025")
    assert got == {("total_revenue", "100")}


def test_a_segment_table_total_column_still_works_with_period_headers(tmp_path: Path) -> None:
    body = _same(
        ("Total 2025", "Consolidated 2024"),
        [("Revenues", "1,000", "900")],
    )
    assert ("total_revenue", "1,000") in verified(tmp_path, body)


# --- scale declarations ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "factor"),
    [
        ("(in millions of RMB)", 1_000_000),
        ("(in CHF millions)", 1_000_000),
        ("(in millions of Swiss francs)", 1_000_000),
        ("(millions)", 1_000_000),
        ("(thousands)", 1_000),
        ("(in tens of thousands)", 10_000),
        ("(in hundreds of millions)", 100_000_000),
        ("(in thousands of Canadian dollars)", 1_000),
    ],
)
def test_scale_declarations_are_recognised(text: str, factor: int) -> None:
    assert [m.factor for m in find_scale_mentions(text)] == [factor]
    assert not has_unclassified_scale_word(text)


def test_shares_in_thousands_and_unknown_scale_words_are_not_declarations() -> None:
    assert find_scale_mentions("(in thousands of shares)") == []
    assert has_unclassified_scale_word("(in half-millions)")


def test_unscaled_citation_is_rejected_next_to_an_unreadable_scale_word(tmp_path: Path) -> None:
    body = _same(_YEARS, caption="(in half-millions)")
    assert verified(tmp_path, body) == set()


def test_declared_millions_verify_only_when_cited_with_their_scale(tmp_path: Path) -> None:
    assert ("total_revenue", "1,000") in verified(tmp_path, _STATEMENT)


def test_guard_version_is_bumped() -> None:
    assert GUARD_VERSION == "2026.12.12-12"


def test_white_text_on_a_dark_header_is_visible_and_hidden_siblings_are_not(tmp_path: Path) -> None:
    body = (
        "<p>(in millions)</p><table>"
        '<tr style="background-color:#003366"><td></td>'
        '<td style="color:#ffffff">Year Ended December 31, 2025</td></tr>'
        "<tr><td>Total revenues</td><td>1,000</td></tr>"
        '<tr style="display:none"><td>Total revenues</td><td>999,999</td></tr></table>'
    )
    assert verified(tmp_path, body) == {("total_revenue", "1,000")}
