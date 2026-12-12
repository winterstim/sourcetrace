"""Round 10: the first clause after an amount, caption durations, percentage columns, codes."""

from pathlib import Path

import pytest
from test_r7_guard_fixtures import _FILLER, _same, verified

from core_verify import (
    GUARD_VERSION,
    FieldCandidate,
    TokenCitation,
    parse_document,
)
from core_verify.currency import apply_currency_guard, currencies_named
from core_verify.labels import apply_label_guard
from extract.doc_types.sec_filing import SEC_FILING_DOC_TYPE

_Y = "for the year ended December 31, 2025"


def test_guard_version_is_current() -> None:
    assert GUARD_VERSION == "2026.12.12-11"


# --- the first clause after the amount ------------------------------------------------------

_LIMITED = [
    f"Revenue was $12.4 million {_Y} in Asia Pacific.",
    f"Revenue was $12.4 million {_Y} from Greater China.",
    f"Revenue was $12.4 million {_Y} from iPhone sales.",
    f"Operating income was $1.0 million {_Y} for Google Cloud.",
    f"Revenue was $12.4 million {_Y} of which $2 million was from product sales.",
    f"Revenue was $12.4 million {_Y} excluding the acquired entity.",
    f"Revenue was $12.4 million {_Y} on a non-GAAP basis.",
    f"Revenue was $12.4 million {_Y} in the fourth quarter alone.",
    f"Revenue was $12.4 million {_Y} from related parties.",
    f"Revenue was $12.4 million {_Y} for fiscal 2024.",
    "Cash and cash equivalents were $5.0 million at December 31, 2025 in our U.S. entities.",
    "Cash and cash equivalents were $5.0 million at December 31, 2025, "
    "of which $3.0 million was held outside the U.S.",
]

_WHOLE = [
    (f"Total revenue was $12.4 million {_Y}, driven by growth in our Data Center business.", "a"),
    (
        f"Total revenue was $12.4 million {_Y}, up from $11.0 million, driven by customer demand.",
        "a",
    ),
    (f"Total revenue was $12.4 million {_Y} (see Note 3 for revenue by segment).", "a"),
    (f"Total revenue was $12.4 million {_Y}, which includes revenue from our subsidiaries.", "a"),
    (
        f"Total revenue was $12.4 million {_Y}, compared to $11.0 million in 2024, "
        "an increase driven primarily by units sold.",
        "a",
    ),
    (f"Total revenue was $12.4 million {_Y}, in line with our expectations.", "a"),
]


@pytest.mark.parametrize("sentence", _LIMITED)
def test_a_tail_that_scopes_the_amount_does_not_verify(tmp_path: Path, sentence: str) -> None:
    got = verified(tmp_path, f"<p>{sentence}</p>")
    first = "$" + sentence.split("$")[1].split()[0]
    assert not any(v == first for _f, v in got), got


@pytest.mark.parametrize(("sentence", "_"), _WHOLE)
def test_an_explaining_tail_keeps_the_amount_verified(
    tmp_path: Path, sentence: str, _: str
) -> None:
    got = verified(tmp_path, f"<p>{sentence}</p>")
    assert ("total_revenue", "$12.4") in got, got


def test_a_scoped_tail_is_stored_as_a_scope_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "d.html"
    path.write_text(
        f"<html><body><p>Revenue was $12.4 million {_Y} in Asia Pacific.</p></body></html>",
        encoding="utf-8",
    )
    doc = parse_document(path, "ab" * 32, cache_dir=tmp_path / "c")
    page = doc.pages[0]
    ids = [t.token_id for t in page.tokens if t.text == "$12.4"]
    candidate = FieldCandidate(
        field_path="total_revenue",
        value="12.4",
        value_type="currency",
        currency="USD",
        citation=TokenCitation(page_num=1, token_ids=ids, source_quote="$12.4"),
    )
    safe, rejected = apply_label_guard(
        doc, [candidate], SEC_FILING_DOC_TYPE.field_labels(), {"total_revenue"}
    )
    assert not safe
    assert rejected[0].reason_detail.startswith("Scope mismatch: ")


# --- caption durations ----------------------------------------------------------------------


def _table(caption: str, cols: tuple[str, str]) -> str:
    return _same(cols, [("Total revenue", "900", "800")], caption=caption)


_DATES = ("December 31, 2025", "December 31, 2024")


@pytest.mark.parametrize(
    "caption",
    ["Fourth quarter fiscal 2025 (in millions)", "Quarterly results, fiscal 2025 (in millions)"],
)
def test_a_quarter_word_beside_fiscal_is_not_a_year(tmp_path: Path, caption: str) -> None:
    assert verified(tmp_path, _table(caption, _DATES)) == set()


def test_a_quarter_label_of_a_quarterly_report_verifies_the_current_column(
    tmp_path: Path,
) -> None:
    note = "<p>Our fiscal year ended December 31, 2025.</p>"
    body = note + _FILLER + _table("(in millions)", ("Q3 FY26", "Q3 FY25"))
    got = verified(tmp_path, body, form="10-Q", end="September 30, 2026")
    assert got == {("total_revenue", "900")}


def test_a_quarter_label_does_not_pass_in_an_annual_report(tmp_path: Path) -> None:
    body = _table("(in millions)", ("Q4 FY25", "Q4 FY24"))
    assert verified(tmp_path, body) == set()


@pytest.mark.parametrize(
    "paragraph",
    [
        "Revenue grew in the first half of the year.",
        "Revenue for the nine months ended December 31, 2025 was strong.",
    ],
)
def test_a_paragraph_above_the_caption_does_not_date_the_table(
    tmp_path: Path, paragraph: str
) -> None:
    body = f"<p>{paragraph}</p>" + _table("(in millions)", ("2025", "2024"))
    assert ("total_revenue", "900") in verified(tmp_path, body)


# --- percentage columns ---------------------------------------------------------------------


def test_a_percentage_column_with_the_same_period_does_not_make_the_amount_ambiguous(
    tmp_path: Path,
) -> None:
    body = _same(
        ("Year Ended December 31, 2025", "Year Ended December 31, 2025"),
        [("", "Amount", "% of revenue"), ("Total revenue", "500", "100%")],
    )
    assert ("total_revenue", "500") in verified(tmp_path, body)


# --- currency codes -------------------------------------------------------------------------


@pytest.mark.parametrize("code", ["NIO", "SAR", "COP", "MAD", "RON", "MUR", "CRC", "PHP", "SDG"])
def test_codes_that_are_also_acronyms_name_no_currency(code: str) -> None:
    assert currencies_named(f"Revenue from {code} 5 million") == set()
    assert currencies_named("EUR 5") == {"EUR"}


def test_a_code_counts_in_a_header_or_next_to_a_number_not_in_a_row_label(
    tmp_path: Path,
) -> None:
    def judged(html: str) -> list[str]:
        path = tmp_path / "c.html"
        path.write_text(f"<html><body>{html}</body></html>", encoding="utf-8")
        doc = parse_document(path, "cd" * 32, cache_dir=tmp_path / "cache")
        page = doc.pages[0]
        ids = [t.token_id for t in page.tokens if t.text == "900"]
        cand = FieldCandidate(
            field_path="total_revenue",
            value="900",
            value_type="currency",
            currency="USD",
            citation=TokenCitation(page_num=1, token_ids=ids, source_quote="900"),
        )
        _safe, rejected = apply_currency_guard(doc, [cand], {"total_revenue"})
        return [r.reason_detail for r in rejected]

    label = (
        "<table><tr><th></th><th>2025</th></tr>"
        "<tr><td>EUR hedge revenue</td><td>900</td></tr></table>"
    )
    header = (
        "<table><tr><th></th><th>EUR 2025</th></tr><tr><td>Revenue</td><td>900</td></tr></table>"
    )
    assert judged(label) == []
    assert judged(header) != []
