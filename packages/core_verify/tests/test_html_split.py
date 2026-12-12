from pathlib import Path

from core_verify import FieldCandidate, TokenCitation, parse_document, verify_extraction

_DOC_ID = "ab" * 32
_FILLER = "".join(
    f"<p>Risk paragraph {i} " + "competition supply chain " * 20 + "</p>" for i in range(60)
)
_INCOME = (
    "<p>CONSOLIDATED STATEMENTS OF OPERATIONS</p><p>(in millions, except per share data)</p>"
    "<table><tr><th>Item</th><th>2025</th><th>2024</th></tr>"
    "<tr><td>Total revenues</td><td>$482.5</td><td>$411.2</td></tr></table>"
)
_NOTES = (
    "<hr><h2>Item 8 Notes</h2><table><tr><th>Segment</th><th>2025</th></tr>"
    "<tr><td>Cash and cash equivalents</td><td>$34.9</td></tr></table>"
)


def _parse(tmp_path: Path, html: str, **kwargs: int):
    path = tmp_path / "doc.html"
    path.write_text(html, encoding="utf-8")
    return parse_document(path, _DOC_ID, cache_dir=tmp_path / "cache", **kwargs)


def _long_html() -> str:
    return (
        f"<html><body><p>ACME Inc annual report</p>{_FILLER}"
        f"<div style='page-break-before: always'>{_INCOME}</div>{_FILLER}{_NOTES}</body></html>"
    )


def test_short_html_stays_one_page(tmp_path: Path) -> None:
    doc = _parse(tmp_path, f"<html><body>{_INCOME}</body></html>")
    assert doc.page_count == 1
    assert doc.pages[0].page_num == 1


def test_long_html_is_split_into_bounded_stable_subpages(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _long_html(), html_page_max_chars=8_000)
    assert doc.page_count > 5
    assert [p.page_num for p in doc.pages] == list(range(1, doc.page_count + 1))
    assert all(len(p.text) <= 8_500 for p in doc.pages)
    for page in doc.pages:
        assert all(t.token_id.startswith(f"p{page.page_num}_t") for t in page.tokens)
    again = _parse(tmp_path, _long_html(), html_page_max_chars=8_000)
    assert [p.tokens_sha256 for p in again.pages] == [p.tokens_sha256 for p in doc.pages]


def test_financial_table_gets_its_own_subpage_and_scale_note_is_carried(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _long_html(), html_page_max_chars=8_000)
    table_pages = [p for p in doc.pages if p.tables]
    assert len(table_pages) == 2
    income, notes = table_pages
    assert "(in millions, except per share data)" in income.text
    # The notes table sits in a later sub-page; the nearest preceding note is carried to it.
    assert "(in millions, except per share data)" in notes.text
    assert notes.text.index("(in millions") < notes.text.index("Segment")


def test_citations_verify_against_subpage_tokens(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _long_html(), html_page_max_chars=8_000)
    page = next(p for p in doc.pages if "Total revenues" in p.text)
    token = next(t for t in page.tokens if t.text == "$482.5")
    candidate = FieldCandidate(
        field_path="total_revenue",
        value="482.5",
        value_type="string",
        citation=TokenCitation(
            page_num=page.page_num, token_ids=[token.token_id], source_quote="$482.5"
        ),
    )
    report = verify_extraction(doc, [candidate])
    assert [v.field_path for v in report.verified] == ["total_revenue"]
    assert report.verified[0].page_num == page.page_num


def test_oversized_table_is_cut_by_rows_and_repeats_header(tmp_path: Path) -> None:
    rows = "".join(f"<tr><td>Line item number {i}</td><td>{i},000</td></tr>" for i in range(400))
    html = (
        "<html><body><p>(in thousands)</p><table><tr><th>Caption</th><th>Amount</th></tr>"
        f"{rows}</table></body></html>"
    )
    doc = _parse(tmp_path, html, html_page_max_chars=3_000)
    assert doc.page_count > 2
    for page in doc.pages:
        assert page.tables
        assert page.tables[0][0] == ["Caption", "Amount"]
        assert "(in thousands)" in page.text
