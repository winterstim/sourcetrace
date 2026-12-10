"""Recorded structured LLM outputs for the golden fixtures, reusable at the network layer.

The citations are resolved against the token ids printed in the prompt, so they always point
at real tokens of the parsed fixtures.
"""

import re

from extract.models import (
    CitationOutput,
    ExtractedFieldOutput,
    ExtractionOutput,
)

_TOKEN_RE = re.compile(r"\[(p(\d+)_t\d{4})\](\S+)")

GOLDEN_INVOICE_1 = "45bed9bca68f0ca5389d5b5e3dae2ffd8fc490ec1c3cb26e318c0cb80f9c3829"
GOLDEN_INVOICE_2 = "12d7e934f9caf7d503550141ec07cc6b9623b4d1a8f3dce29d6993e8b13e543b"
GOLDEN_SEC_HTML = "71fb54cac96ce3653c11e99d297cfec7518be2b589a90c15d9d073dfd5905bd9"


def _parse_prompt_tokens(prompt_text: str) -> list[tuple[int, str, str]]:
    return [
        (int(page_num), token_id, word)
        for token_id, page_num, word in _TOKEN_RE.findall(prompt_text)
    ]


def _find_contiguous_tokens(
    prompt_tokens: list[tuple[int, str, str]],
    phrase: str,
    *,
    preferred_page: int | None = None,
) -> CitationOutput:
    words = phrase.split()
    n = len(words)
    for idx in range(len(prompt_tokens) - n + 1):
        window = prompt_tokens[idx : idx + n]
        page_nums = {p for p, _, _ in window}
        if len(page_nums) != 1:
            continue
        page_num = window[0][0]
        if preferred_page is not None and page_num != preferred_page:
            continue
        if [w for _, _, w in window] == words:
            return CitationOutput(
                page_num=page_num,
                token_ids=[tid for _, tid, _ in window],
                source_quote=phrase,
            )
    raise AssertionError(f"Phrase {phrase!r} not found in formatted prompt tokens")


def _find_token_containing(
    prompt_tokens: list[tuple[int, str, str]],
    substring: str,
    *,
    preferred_page: int | None = None,
) -> CitationOutput:
    for page_num, tid, word in prompt_tokens:
        if preferred_page is not None and page_num != preferred_page:
            continue
        if substring in word:
            return CitationOutput(page_num=page_num, token_ids=[tid], source_quote=word)
    raise AssertionError(f"Substring {substring!r} not found in formatted prompt tokens")


def build_golden_response(user_text: str) -> ExtractionOutput:
    tokens = _parse_prompt_tokens(user_text)

    if GOLDEN_INVOICE_1 in user_text:
        return ExtractionOutput(
            fields=[
                ExtractedFieldOutput(
                    field_path="vendor_name",
                    value="Jones LLC",
                    citation=_find_contiguous_tokens(tokens, "Jones LLC"),
                ),
                ExtractedFieldOutput(
                    field_path="invoice_number",
                    value="INV-2026-1005",
                    citation=_find_contiguous_tokens(tokens, "INV-2026-1005"),
                ),
                ExtractedFieldOutput(
                    field_path="issue_date",
                    value="2026-02-17",
                    citation=_find_contiguous_tokens(tokens, "02/17/2026"),
                ),
                ExtractedFieldOutput(
                    field_path="due_date",
                    value="2026-04-03",
                    citation=_find_contiguous_tokens(tokens, "04/03/2026"),
                ),
                ExtractedFieldOutput(
                    field_path="subtotal_amount",
                    value="8160.25",
                    currency="USD",
                    citation=_find_token_containing(tokens, "8,160.25"),
                ),
                ExtractedFieldOutput(
                    field_path="tax_amount",
                    value="652.82",
                    currency="USD",
                    citation=_find_token_containing(tokens, "652.82"),
                ),
                ExtractedFieldOutput(
                    field_path="total_amount",
                    value="8813.07",
                    currency="USD",
                    citation=_find_token_containing(tokens, "8,813.07"),
                ),
                ExtractedFieldOutput(
                    field_path="currency",
                    value="USD",
                    citation=_find_contiguous_tokens(tokens, "USD"),
                ),
            ]
        )

    if GOLDEN_INVOICE_2 in user_text:
        return ExtractionOutput(
            fields=[
                ExtractedFieldOutput(
                    field_path="vendor_name",
                    value="Cook-Kelly",
                    citation=_find_contiguous_tokens(tokens, "Cook-Kelly"),
                ),
                ExtractedFieldOutput(
                    field_path="invoice_number",
                    value="INV-2026-1021",
                    citation=_find_contiguous_tokens(tokens, "INV-2026-1021"),
                ),
                ExtractedFieldOutput(
                    field_path="issue_date",
                    value="2026-07-02",
                    citation=_find_contiguous_tokens(tokens, "02/07/2026"),
                ),
                ExtractedFieldOutput(
                    field_path="due_date",
                    value="2026-07-17",
                    citation=_find_contiguous_tokens(tokens, "17/07/2026"),
                ),
                ExtractedFieldOutput(
                    field_path="subtotal_amount",
                    value="17464.25",
                    currency="GBP",
                    citation=_find_token_containing(tokens, "17,464.25", preferred_page=2),
                ),
                ExtractedFieldOutput(
                    field_path="tax_amount",
                    value="3492.85",
                    currency="GBP",
                    citation=_find_token_containing(tokens, "3,492.85", preferred_page=2),
                ),
                ExtractedFieldOutput(
                    field_path="total_amount",
                    value="20957.10",
                    currency="GBP",
                    citation=_find_token_containing(tokens, "20,957.10", preferred_page=2),
                ),
                ExtractedFieldOutput(
                    field_path="currency",
                    value="GBP",
                    citation=_find_contiguous_tokens(tokens, "GBP", preferred_page=2),
                ),
            ]
        )

    if GOLDEN_SEC_HTML in user_text:
        return ExtractionOutput(
            fields=[
                ExtractedFieldOutput(
                    field_path="company_name",
                    value="Meridian Orbital Technologies Inc.",
                    citation=_find_contiguous_tokens(tokens, "Meridian Orbital Technologies Inc."),
                ),
                ExtractedFieldOutput(
                    field_path="cik",
                    value="0000900001",
                    citation=_find_contiguous_tokens(tokens, "0000900001"),
                ),
                ExtractedFieldOutput(
                    field_path="filing_date",
                    value="2026-02-24",
                    citation=_find_contiguous_tokens(tokens, "2026-02-24"),
                ),
                ExtractedFieldOutput(
                    field_path="total_revenue",
                    value="482500000.00",
                    currency="USD",
                    citation=_find_contiguous_tokens(tokens, "$482,500,000.00"),
                ),
                ExtractedFieldOutput(
                    field_path="operating_income",
                    value="74125000.00",
                    currency="USD",
                    citation=_find_contiguous_tokens(tokens, "$74,125,000.00"),
                ),
                ExtractedFieldOutput(
                    field_path="cash_equivalents",
                    status="refused",
                    refusal_reason="Cash and equivalents not reported in summary table",
                    citation=None,
                ),
            ]
        )

    raise AssertionError("Unexpected document in mocked golden test")


def edgar_companyfacts(cik: str, name: str) -> dict[str, object]:
    """Recorded SEC companyfacts envelope with company-level fields only (no XBRL facts)."""
    return {"cik": int(cik), "entityName": name, "facts": {}}


def companies_house_profile(number: str, name: str) -> dict[str, object]:
    """Recorded Companies House profile payload."""
    return {
        "company_number": number,
        "company_name": name,
        "company_status": "active",
        "type": "ltd",
        "date_of_creation": "2001-04-14",
        "sic_codes": ["62020"],
        "registered_office_address": {"country": "United Kingdom", "locality": "London"},
    }


# Registry mock answers for the services/registry-sync/config/watchlist.yaml entities.
# The external ids must match the watchlist exactly; the suite asserts that.
REGISTRY_EDGAR = (
    ("0000320193", "Apple Inc."),
    ("0000789019", "Microsoft Corporation"),
    ("0001652044", "Alphabet Inc."),
    ("0001018724", "Amazon.com, Inc."),
    ("0001045810", "NVIDIA Corporation"),
)
REGISTRY_COMPANIES_HOUSE = (
    ("00102498", "BP P.L.C."),
    ("00041424", "Unilever PLC"),
    ("04366849", "Shell plc"),
    ("00445790", "Tesco PLC"),
    ("03888792", "GSK plc"),
)
