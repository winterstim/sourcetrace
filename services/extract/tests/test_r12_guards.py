"""Round 12: fiscal quarters need a known year end, sub-period tails scope, currency words."""

from collections.abc import Callable
from pathlib import Path

import pytest
from test_r7_guard_fixtures import _FILLER, _same, verified
from test_r7_revalidate_parity import _seed

from core_verify import GUARD_VERSION
from core_verify.currency import currencies_named
from core_verify.labels import prose_tail_problem
from core_verify.periods import _nearest_caption
from extract.config import ExtractSettings
from extract.doc_types.sec_filing import SEC_FILING_DOC_TYPE
from extract.models import DocumentInput
from extract.runner import revalidate_verified
from extract.store import fetch_documents_by_ids

_LABELS = SEC_FILING_DOC_TYPE.field_labels()["total_revenue"]
_DATES = ("December 31, 2025", "December 31, 2024")
_ROWS = [("Total revenue", "1,000", "900")]


def test_guard_version_is_r12() -> None:
    assert GUARD_VERSION == "2026.12.12-12"


# --- fiscal quarters: no guessing of the year end ----------------------------------------------


def _quarters(
    tmp_path: Path, cols: tuple[str, str], end: str, note: str = ""
) -> set[tuple[str, str]]:
    body = note + _FILLER + _same(cols, [("Total revenue", "900", "800")], caption="(in millions)")
    return verified(tmp_path, body, form="10-Q", end=end)


@pytest.mark.parametrize(
    ("cols", "end"),
    [
        (("Q2 FY26", "Q2 FY25"), "October 26, 2025"),
        (("Q2 FY26", "Q2 FY25"), "September 30, 2025"),
        (("Q1 FY26", "Q1 FY25"), "September 30, 2025"),
        (("Q3 FY25", "Q2 FY25"), "September 30, 2025"),
        (("Q1 FY26", "Q1 FY25"), "October 31, 2025"),
        (("Q3 FY25", "Q3 FY24"), "June 30, 2025"),
    ],
)
def test_a_quarter_label_with_an_unknown_year_end_is_rejected(
    tmp_path: Path, cols: tuple[str, str], end: str
) -> None:
    assert _quarters(tmp_path, cols, end) == set()


@pytest.mark.parametrize(
    "note",
    [
        "<p>Notes for the years ended December 31, 2025 and 2024.</p>",
        "<p>Pension data for the year ended July 31, 2025 are in Note 9.</p>",
        "<p>Data for the three years ended July 31, 2025.</p>",
        "<p>Warrants expire in the year ending July 31 2026.</p>",
    ],
)
def test_a_plain_year_ended_sentence_does_not_state_the_fiscal_year_end(
    tmp_path: Path, note: str
) -> None:
    assert _quarters(tmp_path, ("Q3 FY26", "Q3 FY25"), "September 30, 2026", note=note) == set()


def test_a_fiscal_year_ended_sentence_in_the_notes_is_enough(tmp_path: Path) -> None:
    note = "<p>Notes for the fiscal years ended December 31, 2025 and 2024.</p>"
    got = _quarters(tmp_path, ("Q3 FY26", "Q3 FY25"), "September 30, 2026", note=note)
    assert got == {("total_revenue", "900")}
    # a calendar year end does not make a September report the second quarter of FY26
    assert _quarters(tmp_path, ("Q2 FY26", "Q2 FY25"), "September 30, 2025", note=note) == set()


@pytest.mark.parametrize(
    ("cols", "end", "note"),
    [
        (("Q3 FY26", "Q3 FY25"), "October 26, 2025", "the fiscal year ended January 26, 2025"),
        (("Q3 FY25", "Q3 FY24"), "June 28, 2025", "the fiscal year ended September 28, 2024"),
        (("Q2 FY26", "Q2 FY25"), "December 31, 2025", "the fiscal year ended June 30, 2025"),
    ],
)
def test_a_stated_fiscal_year_end_still_verifies_the_quarter(
    tmp_path: Path, cols: tuple[str, str], end: str, note: str
) -> None:
    got = _quarters(tmp_path, cols, end, note=f"<p>{note}.</p>")
    assert got == {("total_revenue", "900")}


# --- prose tails: parts of a year scope the amount ---------------------------------------------

_SUB_PERIOD_TAILS = [
    "in the second quarter",
    "in the first half",
    "for the first quarter only",
    "for the first six months",
    "in the third month",
    "in the last month of the quarter",
    "from the prior quarter",
    "from the second quarter",
    "from the prior year quarter",
    "from the quarter ended June 30, 2025",
    "in the same period",
    "from the last 30 days",
    "in the last two weeks of the quarter",
    "in 9 months",
    "from Q2",
    "in Q2",
    "in the last quarter",
    "for the half",
    "for the quarter",
    "in the first quarter, excluding foreign exchange",
    "in the fourth quarter of the year ended December 31, 2025",
    "in the first half of the year ended December 31, 2025",
    "in the last month of the fiscal year ended December 31, 2025",
    "in the last week of the fiscal year ended December 31, 2025",
    "in the same period of the year ended December 31, 2025",
    "in the fourth quarter of fiscal year ended December 31, 2025",
]
_WHOLE_PERIOD_TAILS = [
    "in the third quarter of fiscal 2025",
    "for the first half of 2025",
    "in the fourth quarter of 2025",
    "in the first half of the year",
    "for the three months ended September 30, 2025",
    "for the twelve months ended December 31, 2025",
    "for the 52 weeks ended September 27, 2025",
    "from $95.0 billion for the same period last year",
    "from $95 million in the prior year",
    "up 5% from a year ago",
    "by 12% over the prior period",
    "for fiscal 2025",
]


@pytest.mark.parametrize("tail", _SUB_PERIOD_TAILS)
def test_a_sub_period_tail_limits_the_amount(tail: str) -> None:
    assert prose_tail_problem(f"Total revenue was $100 million {tail}", tail, _LABELS) is not None


@pytest.mark.parametrize("tail", _WHOLE_PERIOD_TAILS)
def test_a_whole_period_tail_keeps_the_amount(tail: str) -> None:
    assert prose_tail_problem(f"Total revenue was $100 million {tail}", tail, _LABELS) is None


@pytest.mark.parametrize(
    "sentence",
    [
        "Total revenue was $100.5 million in the second quarter.",
        "Total revenue was $100.5 million for the first six months.",
        "Total revenue was $100.5 million in the same period.",
    ],
)
def test_a_sub_period_sentence_does_not_verify(tmp_path: Path, sentence: str) -> None:
    got = verified(tmp_path, f"<p>{sentence}</p>", form="10-Q", end="September 30, 2025")
    assert got == set()


# --- currency words next to a code -------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Equity investment in Nio Inc. (NIO)",
        "Trade Desk (TTD)",
        "(1) Includes our minority investment in NIO Inc. and others",
        "(1) Excludes litigation related to CVE and similar matters",
        "(1) Represents shares of ConocoPhillips (COP) held by the plan",
        "Brookfield Asset Management (BAM) Consolidated Statements (in millions)",
        "Note: SCR systems revenue (in millions)",
        "Revenue from software built in PHP (in millions)",
        "Gross margin (MAD)",
    ],
)
def test_a_bare_code_that_is_a_ticker_or_word_names_no_currency(text: str) -> None:
    assert currencies_named(text) == set()


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("Amounts in PLN millions.", "PLN"),
        ("(in PLN)", "PLN"),
        ("(PLN in millions)", "PLN"),
        ("Amounts denominated in ARS", "ARS"),
        ("figures presented in SAR", "SAR"),
        ("Presented in EUR", "EUR"),
    ],
)
def test_a_code_beside_a_money_word_names_a_currency(text: str, code: str) -> None:
    assert code in currencies_named(text)


@pytest.mark.parametrize("label", ["Equity investment in Nio Inc. (NIO)", "Gross margin (MAD)"])
def test_a_label_with_a_bare_ticker_does_not_reject(tmp_path: Path, label: str) -> None:
    rows = [*_ROWS, (label, "5", "6")]
    assert ("total_revenue", "1,000") in verified(tmp_path, _same(_DATES, rows))


def test_a_caption_that_names_a_currency_still_rejects_a_dollar_candidate(tmp_path: Path) -> None:
    for caption in ("Amounts in PLN millions.", "(in EUR millions)"):
        assert verified(tmp_path, _same(_DATES, _ROWS, caption=caption)) == set()


# --- caption merging ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "above",
    [
        "For the year ended December 31, 2024. Amounts in millions.",
        "For the year ended December 31, 2024. (Unaudited)",
        "Condensed Statements. As of December 31, 2024. (in millions)",
    ],
)
def test_a_note_after_a_sentence_case_period_heading_keeps_the_period(above: str) -> None:
    assert "December 31, 2024" in _nearest_caption(above)


@pytest.mark.parametrize(
    "above",
    [
        "Three Months Ended September 30, 2025. See the Quarterly Results Below.",
        "For the year ended December 31, 2024. See the Quarterly Results Below.",
    ],
)
def test_a_following_full_sentence_is_not_merged(above: str) -> None:
    assert "2025" not in _nearest_caption(above) and "2024" not in _nearest_caption(above)


# --- revalidation of a value whose document row is gone ----------------------------------------


def test_fetching_documents_can_report_ids_without_a_row(
    clean_extract_env: ExtractSettings,
) -> None:
    missing: list[str] = []
    got = fetch_documents_by_ids(clean_extract_env, ["f" * 64], missing=missing)
    assert got == [] and missing == ["f" * 64]
    with pytest.raises(ValueError, match="not found"):
        fetch_documents_by_ids(clean_extract_env, ["f" * 64])


def test_a_stored_value_without_a_document_row_is_skipped_and_counted(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = _seed(clean_extract_env, seed_docs)

    def no_row(
        _settings: object, ids: list[str], *, rejected: object = None, missing: list[str]
    ) -> list[DocumentInput]:
        missing.extend(ids)
        return []

    monkeypatch.setattr("extract.runner.fetch_documents_by_ids", no_row)
    result = revalidate_verified(settings=clean_extract_env, dry_run=True)
    assert (result.docs_skipped, result.docs_failed, result.docs_checked) == (1, 0, 0)
    assert (result.values_skipped, result.values_total) == (1, 1)
    assert doc.doc_id


def test_a_bracketed_code_on_a_money_label_names_a_currency(tmp_path: Path) -> None:
    rows = [*_ROWS, ("Other revenue (PLN)", "5", "6")]
    assert ("total_revenue", "1,000") not in verified(tmp_path, _same(_DATES, rows))


def test_a_ticker_on_a_money_label_after_a_company_name_does_not_reject(tmp_path: Path) -> None:
    rows = [*_ROWS, ("Revenue from Nio Inc. (NIO)", "5", "6")]
    assert ("total_revenue", "1,000") in verified(tmp_path, _same(_DATES, rows))
