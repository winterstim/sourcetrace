"""Round 11: currency in captions and labels, prose tails, fiscal quarters, caption sentences."""

from pathlib import Path

import pytest
from test_r7_guard_fixtures import _FILLER, _same, verified

from core_verify import GUARD_VERSION
from core_verify.currency import currencies_named
from core_verify.labels import prose_tail_problem
from core_verify.periods import _nearest_caption
from extract.doc_types.sec_filing import SEC_FILING_DOC_TYPE

_DATES = ("December 31, 2025", "December 31, 2024")
_ROWS = [("Total revenue", "1,000", "900")]


def test_guard_version_is_r11() -> None:
    assert GUARD_VERSION == "2026.12.12-12"


# --- currency named in a caption, header or note keeps the full ISO set ------------------------


@pytest.mark.parametrize("code", ["PLN", "RON", "ARS", "SAR", "PHP", "GEL", "MNT", "CRC"])
def test_a_caption_that_names_any_iso_currency_rejects_a_dollar_candidate(
    tmp_path: Path, code: str
) -> None:
    body = _same(_DATES, _ROWS, caption=f"Amounts in {code} millions.")
    assert verified(tmp_path, body) == set()


@pytest.mark.parametrize("code", ["PLN", "SAR", "NIO", "COP"])
def test_a_scale_note_that_names_a_currency_rejects_a_dollar_candidate(
    tmp_path: Path, code: str
) -> None:
    assert verified(tmp_path, _same(_DATES, _ROWS, caption=f"({code} in millions)")) == set()
    assert verified(tmp_path, _same(_DATES, _ROWS, caption=f"(in {code} millions)")) == set()


def test_a_header_cell_that_names_a_currency_rejects_a_dollar_candidate(tmp_path: Path) -> None:
    cols = ("December 31, 2025 PLN", "December 31, 2024 PLN")
    assert verified(tmp_path, _same(cols, _ROWS)) == set()


@pytest.mark.parametrize(
    "caption",
    [
        "Amounts in USD millions, MAD note.",
        "NIO Inc. Consolidated Statements of Operations (in millions)",
        "SAR Holdings Consolidated Statements (in millions)",
        "(in millions of U.S. dollars, except per share data) ALL figures unaudited",
    ],
)
def test_an_acronym_in_a_caption_that_is_not_money_does_not_reject(
    tmp_path: Path, caption: str
) -> None:
    assert ("total_revenue", "1,000") in verified(tmp_path, _same(_DATES, _ROWS, caption=caption))


def test_prose_and_body_cells_keep_the_reduced_set() -> None:
    assert currencies_named("Revenue from PLN 5 million", iso="adjacent") == set()
    assert currencies_named("Amounts in PLN millions.") == {"PLN"}
    assert currencies_named("Amounts in EUR millions.") == {"EUR"}


# --- currency in a label column or a footnote row ----------------------------------------------


def test_a_footnote_row_naming_a_currency_rejects_a_dollar_candidate(tmp_path: Path) -> None:
    rows = [*_ROWS, ("(1) Figures presented in EUR", "", "")]
    assert verified(tmp_path, _same(_DATES, rows)) == set()


def test_a_footnote_row_naming_a_less_common_currency_rejects(tmp_path: Path) -> None:
    rows = [*_ROWS, ("(1) Figures presented in PLN", "", "")]
    assert verified(tmp_path, _same(_DATES, rows)) == set()
    rows = [*_ROWS, ("* All amounts are expressed in euros", "", "")]
    assert verified(tmp_path, _same(_DATES, rows)) == set()


def test_a_currency_in_a_row_label_rejects_a_dollar_candidate(tmp_path: Path) -> None:
    rows = [("Total revenue (EUR)", "1,000", "900"), ("Operating income", "200", "180")]
    assert verified(tmp_path, _same(_DATES, rows)) == set()


@pytest.mark.parametrize(
    "label",
    ["Investment in NIO", "COP adjustments", "Sar Holdings note", "EUR hedge revenue"],
)
def test_a_word_that_looks_like_a_code_in_a_label_does_not_reject(
    tmp_path: Path, label: str
) -> None:
    rows = [*_ROWS, (label, "1", "2")]
    assert ("total_revenue", "1,000") in verified(tmp_path, _same(_DATES, rows))


def test_a_plain_footnote_does_not_reject(tmp_path: Path) -> None:
    rows = [*_ROWS, ("(1) Includes the effect of the acquisition completed in 2025", "", "")]
    assert ("total_revenue", "1,000") in verified(tmp_path, _same(_DATES, rows))


# --- prose tails ------------------------------------------------------------------------------

_LABELS = SEC_FILING_DOC_TYPE.field_labels()["total_revenue"]

_WHOLE_TAILS = [
    "for the three months ended September 30, 2025",
    "for the quarter ended September 30, 2025",
    "in the third quarter of fiscal 2025",
    "for fiscal 2025",
    "in fiscal year 2025",
    "from $95 million in the prior year",
    "from $95.0 billion for the same period last year",
    "compared to $95 million in the prior year",
    "up 5% from a year ago",
    "for the first half of 2025",
    "for the twelve months ended December 31, 2025",
    "for the 52 weeks ended September 27, 2025",
    "for the thirteen weeks ended",
    "on a consolidated basis",
    "on a GAAP basis",
    "by 12% over the prior period",
    "from continuing operations",
    "in the fourth quarter of 2025",
    "for the year then ended",
    "for the three months ended September 30, 2025 and September 30, 2024, respectively",
    "which includes revenue from our subsidiaries",
]

_SCOPED_TAILS = [
    "in the third quarter",
    "for the quarter",
    "in the current quarter",
    "in Q3",
    "from our Cloud segment",
    "in the United States",
    "generated by our subsidiaries",
    "from our subsidiary",
    "of which $60 million was from the United States",
    "excluding acquisitions",
    "on an organic basis",
    "on a constant currency basis",
    "on a non-GAAP basis",
    "from the sale of products and services",
    "from Services",
    "from the Americas segment for the year ended December 31, 2025",
    "for the Americas for the year ended December 31, 2025",
    "for the year ended December 31, 2025, for the Americas segment",
    "and $20 million was from our UK subsidiary",
    "with Cloud contributing $60 million",
    "driven by the Cloud segment",
    "which includes the Cloud segment",
    "before intersegment eliminations",
    "for the year ended December 31, 2025 (Americas segment)",
    "for the year ended December 31, 2025 - Americas division",
    "for the year ended December 31, 2025 (geographic region: Europe)",
    "from continuing operations in Japan",
    "for the first half of 2025 in the Asia region",
]


@pytest.mark.parametrize("tail", _WHOLE_TAILS)
def test_a_period_or_comparison_tail_keeps_the_amount_whole(tail: str) -> None:
    assert prose_tail_problem(f"Total revenue was $100 million {tail}", tail, _LABELS) is None


@pytest.mark.parametrize("tail", _SCOPED_TAILS)
def test_a_scope_in_the_tail_limits_the_amount(tail: str) -> None:
    assert prose_tail_problem(f"Total revenue was $100 million {tail}", tail, _LABELS) is not None


# --- fiscal quarters ---------------------------------------------------------------------------


def _quarters(
    tmp_path: Path, cols: tuple[str, str], end: str, note: str = "", form: str = "10-Q"
) -> set[tuple[str, str]]:
    body = note + _FILLER + _same(cols, [("Total revenue", "900", "800")], caption="(in millions)")
    return verified(tmp_path, body, form=form, end=end)


_FYE_JAN = "<p>Our Annual Report on Form 10-K for the fiscal year ended January 26, 2025.</p>"
_FYE_SEP = "<p>Our fiscal year ended September 27, 2024.</p>"
_FYE_JUN = "<p>Our fiscal year ended June 30, 2025.</p>"
_FYE_DEC = "<p>Our fiscal year ended December 31, 2024.</p>"
_FYE_DEC_YEARS = "<p>Notes for the fiscal years ended December 31, 2025 and 2024.</p>"


@pytest.mark.parametrize(
    ("cols", "end", "note", "kept"),
    [
        # stated year end: the label is read directly
        (("Q3 FY26", "Q3 FY25"), "October 26, 2025", _FYE_JAN, {"900"}),
        (("Q3 FY25", "Q3 FY24"), "June 28, 2025", _FYE_SEP, {"900"}),
        (("Q2 FY26", "Q2 FY25"), "December 31, 2025", _FYE_JUN, {"900"}),
        (("Q3 FY26", "Q3 FY25"), "September 30, 2025", _FYE_JAN, set()),
        (("Q4 FY25", "Q4 FY24"), "September 30, 2025", _FYE_DEC, set()),
        (("Q3 FY27", "Q3 FY26"), "October 26, 2025", _FYE_JAN, set()),
        # year end said as "fiscal years ended" in the notes
        (("Q3 FY26", "Q3 FY25"), "September 30, 2026", _FYE_DEC_YEARS, {"900"}),
        # unknown year end: not guessed, goes to review
        (("Q3 FY26", "Q3 FY25"), "October 26, 2025", "", set()),
        (("Q3 FY25", "Q3 FY24"), "June 28, 2025", "", set()),
        (("Q2 FY26", "Q2 FY25"), "December 31, 2025", "", set()),
        (("Q3 FY25", "Q3 FY24"), "September 30, 2025", "", set()),
        (("Q2 FY26", "Q2 FY25"), "October 26, 2025", "", set()),
        (("Q1 FY26", "Q1 FY25"), "September 30, 2025", "", set()),
    ],
)
def test_a_fiscal_quarter_label_is_read_only_against_a_known_fiscal_year_end(
    tmp_path: Path, cols: tuple[str, str], end: str, note: str, kept: set[str]
) -> None:
    got = {cell for _field, cell in _quarters(tmp_path, cols, end, note=note)}
    assert got == kept


def test_a_sequential_quarter_is_not_the_current_one_when_the_table_shows_both(
    tmp_path: Path,
) -> None:
    got = _quarters(tmp_path, ("Q2 FY26", "Q3 FY26"), "October 26, 2025", note=_FYE_JAN)
    assert got == {("total_revenue", "800")}


@pytest.mark.parametrize(
    ("cols", "kept"),
    [
        (("Q3 FY26", "Q3 FY25"), {("total_revenue", "900")}),
        (("Q2 FY26", "Q3 FY26"), {("total_revenue", "800")}),
        (("Q2 FY26", "Q1 FY26"), set()),
        (("Q3 FY25", "Q3 FY24"), set()),
    ],
)
def test_a_stated_fiscal_year_end_decides_the_fiscal_quarter(
    tmp_path: Path, cols: tuple[str, str], kept: set[tuple[str, str]]
) -> None:
    assert _quarters(tmp_path, cols, "October 26, 2025", note=_FYE_JAN) == kept


def test_a_fiscal_quarter_label_is_rejected_in_an_annual_report(tmp_path: Path) -> None:
    got = _quarters(tmp_path, ("Q4 FY25", "Q4 FY24"), "December 31, 2025", form="10-K")
    assert got == set()


# --- caption sentences -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "above",
    [
        "Three Months Ended September 30, 2025. (Unaudited)",
        "Three Months Ended September 30, 2025. Amounts in millions.",
        "Condensed Consolidated Statements of Operations. Three Months Ended September 30, 2025. "
        "(in millions)",
    ],
)
def test_a_short_note_after_a_dated_heading_keeps_the_date(above: str) -> None:
    assert "September 30, 2025" in _nearest_caption(above)


@pytest.mark.parametrize(
    ("above", "kept"),
    [
        (
            "Revenue for the nine months ended December 31, 2025 was strong. (in millions)",
            "(in millions)",
        ),
        ("Revenue grew in the first half of the year. (in millions)", "(in millions)"),
        ("Results are below. Three Months Ended September 30, 2025", "Three Months Ended"),
    ],
)
def test_a_sentence_before_the_caption_is_still_cut_off(above: str, kept: str) -> None:
    assert _nearest_caption(above).startswith(kept)


def test_a_dated_heading_with_a_note_dates_the_table(tmp_path: Path) -> None:
    body = "<p>Three Months Ended September 30, 2025. (Unaudited)</p>" + _same(
        ("", ""), [("Total revenue", "900", "")], caption=""
    )
    got = verified(tmp_path, body, form="10-Q", end="September 30, 2025")
    assert ("total_revenue", "900") in got
