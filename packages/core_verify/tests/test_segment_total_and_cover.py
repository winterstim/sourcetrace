"""Row-level segment blocks never verify as a consolidated total; the cover period is exact.

The tables are the shapes of two real quarterly filings: Microsoft's segment note (blocks
opened by a text-only row, then a "Total" block) and Amazon's segment results (a block per
region, then "Consolidated").
"""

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

_DOC_ID = "cd" * 32
_COVER = "FORM 10-Q QUARTERLY REPORT For the quarterly period ended September 30, 2026"


def _row(*cells: str) -> str:
    return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


_MSFT = (
    "<table>"
    + _row("(In millions)", "", "")
    + _row("Three Months Ended September 30,", "2026", "2025")
    + _row("Agents and Infra", "", "")
    + _row("Revenue", "$ 76,795", "$ 61,672")
    + _row("Operating income", "$ 40,558", "$ 32,718")
    + _row("Devices and Consumer", "", "")
    + _row("Revenue", "$ 15,484", "$ 16,001")
    + _row("Operating income", "$ 5,357", "$ 5,243")
    + _row("Total", "", "")
    + _row("Revenue", "$ 92,279", "$ 77,673")
    + _row("Operating income", "$ 45,915", "$ 37,961")
    + "</table>"
)
_AMAZON = (
    "<table>"
    + _row("(In millions)", "", "")
    + _row("Three Months Ended September 30,", "2025", "2026")
    + _row("North America", "", "")
    + _row("Net sales", "$ 106,267", "$ 112,852")
    + _row("Operating income", "$ 4,789", "$ 8,723")
    + _row("AWS", "", "")
    + _row("Net sales", "$ 30,873", "$ 42,232")
    + _row("Operating income", "$ 10,160", "$ 16,621")
    + _row("Consolidated", "", "")
    + _row("Net sales", "$ 167,702", "$ 200,606")
    + _row("Operating income", "$ 19,171", "$ 27,461")
    + "</table>"
)
_INCOME = (
    "<table>"
    + _row("(In millions)", "", "")
    + _row("Three Months Ended September 30,", "2026", "2025")
    + _row("Revenue", "", "")
    + _row("Product", "$ 10,000", "$ 9,000")
    + _row("Total revenue", "$ 92,279", "$ 77,673")
    + _row("Operating expenses", "", "")
    + _row("Research and development", "$ 7,000", "$ 6,500")
    + _row("Operating income", "$ 45,915", "$ 37,961")
    + "</table>"
)


def _parse(tmp_path: Path, body: str, cover: str = _COVER, *, name: str = "doc") -> ParsedDocument:
    path = tmp_path / f"{name}.html"
    path.write_text(f"<html><body><p>{cover}</p>{body}</body></html>", encoding="utf-8")
    return parse_document(path, _DOC_ID, cache_dir=tmp_path / "cache")


def _find(doc: ParsedDocument, text: str) -> tuple[ParsedPage, str]:
    for page in doc.pages:
        for token in page.tokens:
            if token.text == text:
                return page, token.token_id
    raise AssertionError(text)


def _verify(doc: ParsedDocument, number: str, field: str = "total_revenue") -> tuple[bool, str]:
    page, token_id = _find(doc, number)
    candidate = FieldCandidate(
        field_path=field,
        value=number.replace(",", ""),
        value_type="number",
        scale_factor=1,
        citation=TokenCitation(page_num=page.page_num, token_ids=[token_id], source_quote=number),
    )
    report = verify_extraction_with_scale_guard(
        doc,
        [candidate],
        period_field_paths={field},
        total_field_paths={field},
        document_form_type="10-Q",
    )
    return (True, "") if report.verified else (False, report.rejected[0].reason_detail)


@pytest.mark.parametrize(
    ("body", "number", "block"),
    [
        (_MSFT, "76,795", "Agents and Infra"),
        (_MSFT, "15,484", "Devices and Consumer"),
        (_MSFT, "40,558", "Agents and Infra"),
        (_AMAZON, "112,852", "North America"),
        (_AMAZON, "42,232", "AWS"),
        (_AMAZON, "8,723", "North America"),
    ],
)
def test_segment_block_cell_is_not_a_consolidated_total(
    tmp_path: Path, body: str, number: str, block: str
) -> None:
    doc = _parse(tmp_path, body)
    ok, detail = _verify(doc, number, "total_revenue")
    assert not ok
    assert "Segment mismatch" in detail and block in detail


@pytest.mark.parametrize(
    ("body", "number"),
    [(_MSFT, "92,279"), (_MSFT, "45,915"), (_AMAZON, "200,606"), (_AMAZON, "27,461")],
)
def test_total_block_cell_still_verifies(tmp_path: Path, body: str, number: str) -> None:
    ok, detail = _verify(_parse(tmp_path, body), number)
    assert ok, detail


@pytest.mark.parametrize("number", ["92,279", "45,915", "10,000"])
def test_income_statement_with_section_labels_is_not_a_segment_table(
    tmp_path: Path, number: str
) -> None:
    doc = _parse(tmp_path, _INCOME)
    ok, detail = _verify(doc, number)
    assert ok or "segment" not in detail


def test_fields_not_marked_total_may_cite_a_segment(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _MSFT)
    page, token_id = _find(doc, "76,795")
    candidate = FieldCandidate(
        field_path="segment_revenue",
        value="76795",
        value_type="number",
        citation=TokenCitation(page_num=1, token_ids=[token_id], source_quote="76,795"),
    )
    report = verify_extraction_with_scale_guard(
        doc, [candidate], period_field_paths={"segment_revenue"}, document_form_type="10-Q"
    )
    assert report.verified and page.page_num == 1


# --- cover period ----------------------------------------------------------------------------


def test_cover_sentence_beats_an_earlier_decoy(tmp_path: Path) -> None:
    decoy = (
        "<p>Results for the year ended December 31, 2025 were reported earlier. "
        "The period ended June 30, 2026 was unusual.</p>"
    )
    doc = _parse(tmp_path, "", cover=decoy + _COVER)
    period = document_period(doc)
    assert (str(period.end), period.form, period.consistent) == ("2026-09-30", "Q", True)


def test_hidden_xbrl_header_text_is_not_the_cover(tmp_path: Path) -> None:
    hidden = (
        "<div style='display:none'><ix:header>fiscal year ended March 31, 2025 "
        "quarterly period ended March 31, 2025</ix:header></div>"
    )
    doc = _parse(tmp_path, "", cover=hidden + _COVER)
    period = document_period(doc)
    assert str(period.end) == "2026-09-30" and period.form == "Q" and period.consistent


def test_prose_naming_a_form_and_a_fiscal_year_is_not_the_cover(tmp_path: Path) -> None:
    prose = "<p>See our Annual Report on Form 10-K for the fiscal year ended June 30, 2026.</p>"
    doc = _parse(tmp_path, "", cover=_COVER + prose)
    period = document_period(doc)
    assert str(period.end) == "2026-09-30" and period.consistent


def test_two_cover_sentences_that_disagree_fail_closed(tmp_path: Path) -> None:
    other = "FORM 10-Q For the quarterly period ended June 30, 2026"
    doc = _parse(tmp_path, "", cover=f"{_COVER} <p>{other}</p>")
    period = document_period(doc)
    assert not period.consistent and period.end is None
    ok, detail = _verify(
        _parse(tmp_path, _AMAZON, cover=f"{_COVER} <p>{other}</p>", name="d2"), "200,606"
    )
    assert not ok and "Period mismatch" in detail


def test_cover_fiscal_year_for_a_10k(tmp_path: Path) -> None:
    cover = "FORM 10-K ANNUAL REPORT For the fiscal year ended June 30, 2026"
    period = document_period(_parse(tmp_path, "", cover=cover))
    assert (str(period.end), period.form) == ("2026-06-30", "K")
