"""The label rules of the financial-report type accept the labels of real statements only."""

from pathlib import Path

import pytest

from core_verify import (
    FieldCandidate,
    TokenCitation,
    parse_document,
    verify_extraction_with_scale_guard,
)
from extract.doc_types.sec_filing import SEC_FILING_DOC_TYPE

_LABELS = SEC_FILING_DOC_TYPE.field_labels()

_TRUE = {
    "total_revenue": [
        "Total net sales",
        "Net sales",
        "Net Sales:",
        "Revenue",
        "Revenues",
        "Total revenue",
        "Total revenues",
        "Consolidated revenues",
        "Net sales (1)",
    ],
    "operating_income": [
        "Operating income",
        "Income from operations",
        "Total income from operations",
        "Operating income/(loss)",
        "Operating income (loss)",
    ],
    "cash_equivalents": [
        "Cash and cash equivalents",
        "Cash and cash equivalents, end of period",
        "Total cash and cash equivalents",
    ],
}
_WRONG = {
    "total_revenue": [
        "Total cost of sales",
        "Total operating expenses",
        "Cost of revenue",
        "Percentage of total net sales",
        "Net sales mix",
        "Total",
        "Consolidated",
        "Google Services",
        "North America",
        "Products",
        "Deferred revenue",
        "Revenue growth",
        "Segment operating income",
    ],
    "operating_income": [
        "Total operating expenses",
        "Segment operating income",
        "Total non-operating income",
        "Operating margin",
        "Other income, net",
        "Net income",
    ],
    "cash_equivalents": [
        "Increase/(Decrease) in cash, cash equivalents",
        "Net change in cash and cash equivalents",
        "Effect of foreign exchange rates on cash and cash equivalents",
        "Cash and cash equivalents, beginning of period",
        "Cash, cash equivalents, and restricted cash and cash equivalents, ending balances",
    ],
}


@pytest.mark.parametrize(
    ("field", "label"), [(f, label) for f, labels in _TRUE.items() for label in labels]
)
def test_labels_of_real_statements_match(field: str, label: str) -> None:
    assert _LABELS[field].matches_row(label)


@pytest.mark.parametrize(
    ("field", "label"), [(f, label) for f, labels in _WRONG.items() for label in labels]
)
def test_labels_of_other_rows_do_not_match(field: str, label: str) -> None:
    assert not _LABELS[field].matches_row(label)


def test_only_the_numeric_statement_fields_carry_label_rules() -> None:
    assert set(_LABELS) == {"total_revenue", "operating_income", "cash_equivalents"}


def test_phrases_name_the_field_in_text_but_not_its_look_alikes() -> None:
    revenue = _LABELS["total_revenue"]
    assert revenue.mentioned_in("Total revenue was $94.6 billion")
    assert revenue.mentioned_in("Net sales increased 6%")
    assert not revenue.mentioned_in("the expected future recognition of unearned revenue")
    assert not revenue.mentioned_in("Cost of revenue was $20.0 billion")
    assert _LABELS["operating_income"].mentioned_in("Operating income was $45.9 billion")
    assert not _LABELS["operating_income"].mentioned_in("Net income was $45.9 billion")


def _row(*cells: str) -> str:
    return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


def test_a_statement_verifies_its_own_rows_only(tmp_path: Path) -> None:
    html = (
        "<html><body><p>FORM 10-Q For the quarterly period ended September 30, 2026</p>"
        "<p>(in millions)</p><table>"
        + _row("", "Three Months Ended September 30, 2026", "Three Months Ended September 30, 2025")
        + _row("Net sales", "$ 109,417", "$ 102,466")
        + _row("Total cost of sales", "$ 58,000", "$ 55,000")
        + _row("Operating income", "$ 35,695", "$ 32,966")
        + "</table></body></html>"
    )
    path = tmp_path / "s.html"
    path.write_text(html, encoding="utf-8")
    doc = parse_document(path, "ab" * 32, cache_dir=tmp_path / "cache")
    page = doc.pages[0]
    note = next(i for i, t in enumerate(page.tokens) if t.text == "(in")
    scale = [page.tokens[note].token_id, page.tokens[note + 1].token_id]
    by_text = {t.text: t.token_id for t in page.tokens}
    outcomes: dict[str, bool] = {}
    for field, number in (
        ("total_revenue", "109,417"),
        ("total_revenue", "58,000"),
        ("operating_income", "35,695"),
        ("operating_income", "58,000"),
    ):
        candidate = FieldCandidate(
            field_path=field,
            value=number.replace(",", ""),
            value_type="currency",
            currency="USD",
            scale_factor=1_000_000,
            scale_citation=TokenCitation(page_num=1, token_ids=scale, source_quote="(in millions)"),
            citation=TokenCitation(page_num=1, token_ids=[by_text[number]], source_quote=number),
        )
        report = verify_extraction_with_scale_guard(
            doc,
            [candidate],
            scale_field_paths={"total_revenue", "operating_income"},
            period_field_paths={"total_revenue", "operating_income"},
            total_field_paths={"total_revenue", "operating_income"},
            document_form_type="10-Q",
            field_labels=SEC_FILING_DOC_TYPE.field_labels(),
        )
        outcomes[f"{field}:{number}"] = bool(report.verified)
    assert outcomes == {
        "total_revenue:109,417": True,
        "total_revenue:58,000": False,
        "operating_income:35,695": True,
        "operating_income:58,000": False,
    }
