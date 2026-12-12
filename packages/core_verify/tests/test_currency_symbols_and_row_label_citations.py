"""Currency symbols become ISO codes, and a citation that adds its row label still verifies."""

from pathlib import Path

from core_verify import (
    FieldCandidate,
    FieldLabels,
    ParsedDocument,
    TokenCitation,
    parse_document,
    verify_extraction_with_scale_guard,
)

_DOC_ID = "ab" * 32
_COVER = "FORM 10-Q QUARTERLY REPORT For the quarterly period ended September 30, 2026"
_CASH = FieldLabels(
    (r"(?:total )?cash and cash equivalents(?:,? (?:at )?end of (?:the )?(?:period|year))?",),
    (r"\bcash and cash equivalents\b",),
)
_PATHS = {"cash_equivalents"}


def _row(*cells: str) -> str:
    return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


_TABLE = (
    "<p>(in millions)</p><table>"
    + _row("", "Three Months Ended September 30, 2026", "Three Months Ended September 30, 2025")
    + _row("Cash and cash equivalents", "$", "55,783", "$", "48,000")
    + _row("Total assets", "$", "90,000", "$", "80,000")
    + "</table>"
)


def _parse(tmp_path: Path, body: str = _TABLE, extra: str = "") -> ParsedDocument:
    path = tmp_path / "doc.html"
    path.write_text(f"<html><body><p>{_COVER}</p>{extra}{body}</body></html>", encoding="utf-8")
    return parse_document(path, _DOC_ID, cache_dir=tmp_path / "cache")


def _ids(doc: ParsedDocument, phrase: str) -> list[str]:
    page = doc.pages[0]
    words = phrase.split()
    texts = [t.text for t in page.tokens]
    hit = next(i for i in range(len(texts)) if texts[i : i + len(words)] == words)
    return [page.tokens[hit + k].token_id for k in range(len(words))]


def _verify(
    doc: ParsedDocument,
    phrase: str,
    *,
    ids: list[str] | None = None,
    value: str = "55783",
    currency: str | None = "USD",
    quote: str | None = None,
) -> tuple[bool, str, str | None]:
    scale_ids = _ids(doc, "(in millions)")
    cand = FieldCandidate(
        field_path="cash_equivalents",
        value=value,
        value_type="currency",
        currency=currency,
        scale_factor=1_000_000,
        scale_citation=TokenCitation(page_num=1, token_ids=scale_ids, source_quote="(in millions)"),
        citation=TokenCitation(
            page_num=1, token_ids=ids or _ids(doc, phrase), source_quote=quote or phrase
        ),
    )
    report = verify_extraction_with_scale_guard(
        doc,
        [cand],
        scale_field_paths=_PATHS,
        period_field_paths=_PATHS,
        document_form_type="10-Q",
        field_labels={"cash_equivalents": _CASH},
    )
    if report.verified:
        return True, "", report.verified[0].currency
    rej = report.rejected[0]
    return False, f"{rej.reason_code} {rej.reason_detail}", None


def test_cell_alone_verifies_as_baseline(tmp_path: Path) -> None:
    ok, detail, _ = _verify(_parse(tmp_path), "55,783")
    assert ok, detail


def test_citation_with_row_label_and_cell_verifies(tmp_path: Path) -> None:
    doc = _parse(tmp_path)
    ok, detail, _ = _verify(doc, "Cash and cash equivalents $ 55,783")
    assert ok, detail


def test_row_label_citation_still_meets_the_period_guard(tmp_path: Path) -> None:
    doc = _parse(tmp_path)
    ids = _ids(doc, "Cash and cash equivalents") + _ids(doc, "48,000")
    ok, detail, _ = _verify(
        doc, "x", ids=ids, value="48000", quote="Cash and cash equivalents 48,000"
    )
    assert not ok and "Cell" not in detail and "TOKEN" not in detail


def test_label_with_two_cells_is_not_trimmed(tmp_path: Path) -> None:
    ok, detail, _ = _verify(_parse(tmp_path), "Cash and cash equivalents $ 55,783 $ 48,000")
    assert not ok and "Cell mismatch" in detail


def test_label_of_another_row_is_not_accepted(tmp_path: Path) -> None:
    doc = _parse(tmp_path)
    page = doc.pages[0]
    texts = [t.text for t in page.tokens]
    i = texts.index("Total")
    ids = [t.token_id for t in page.tokens[i : i + 2]] + _ids(doc, "55,783")
    cand = FieldCandidate(
        field_path="cash_equivalents",
        value="55783",
        value_type="currency",
        currency="USD",
        scale_factor=1_000_000,
        scale_citation=TokenCitation(
            page_num=1, token_ids=_ids(doc, "(in millions)"), source_quote="(in millions)"
        ),
        citation=TokenCitation(page_num=1, token_ids=ids, source_quote="Total assets 55,783"),
    )
    report = verify_extraction_with_scale_guard(
        doc,
        [cand],
        scale_field_paths=_PATHS,
        period_field_paths=_PATHS,
        document_form_type="10-Q",
        field_labels={"cash_equivalents": _CASH},
    )
    assert not report.verified


def test_us_dollar_symbols_become_usd(tmp_path: Path) -> None:
    doc = _parse(tmp_path)
    for written in ("US$", "USD $", "usd", "U.S.$"):
        ok, detail, currency = _verify(doc, "55,783", currency=written)
        assert ok and currency == "USD", (written, detail)


def test_plain_dollar_sign_is_usd_when_the_document_names_us_dollars(tmp_path: Path) -> None:
    doc = _parse(tmp_path, extra="<p>Amounts are in U.S. dollars.</p>")
    ok, detail, currency = _verify(doc, "55,783", currency="$")
    assert ok and currency == "USD", detail


def test_plain_dollar_sign_without_evidence_stays_invalid(tmp_path: Path) -> None:
    ok, detail, _ = _verify(_parse(tmp_path), "55,783", currency="$")
    assert not ok and "Invalid currency code" in detail


def test_plain_dollar_sign_is_not_usd_next_to_another_currency(tmp_path: Path) -> None:
    body = _TABLE.replace("<table>", "<p>Amounts in euros.</p><table>")
    doc = _parse(tmp_path, body, extra="<p>Amounts are in U.S. dollars.</p>")
    ok, detail, _ = _verify(doc, "55,783", currency="$")
    assert not ok and "Currency mismatch" in detail


def test_euro_and_pound_symbols_map_but_do_not_pass_a_dollar_table(tmp_path: Path) -> None:
    doc = _parse(tmp_path, _TABLE.replace("$", "€"))
    ok, detail, currency = _verify(doc, "55,783", currency="€")
    assert ok and currency == "EUR", detail
    ok, detail, _ = _verify(doc, "55,783", currency="£")
    assert not ok and "Currency mismatch" in detail


def test_yen_sign_stays_ambiguous(tmp_path: Path) -> None:
    ok, detail, _ = _verify(_parse(tmp_path), "55,783", currency="¥")
    assert not ok and "Invalid currency code" in detail
