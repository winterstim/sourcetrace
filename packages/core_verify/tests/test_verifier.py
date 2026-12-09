from decimal import Decimal
from pathlib import Path

import pytest
from rapidfuzz import fuzz
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from core_verify import (
    FieldCandidate,
    NormalizedNumeric,
    PageToken,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    RejectedField,
    TokenCitation,
    compute_tokens_sha256,
    format_page_tokens,
    parse_document,
    tokens_in_padded_box,
    verify_extraction,
)


def _make_doc(
    tokens: list[PageToken],
    *,
    ocr_used: bool = False,
    ocr_confidence: float | None = None,
    extra_pages: int = 0,
) -> ParsedDocument:
    page1 = ParsedPage(
        page_num=1,
        width_pt=612.0,
        height_pt=792.0,
        rotation_applied=0,
        ocr_used=ocr_used,
        ocr_confidence=ocr_confidence,
        text=" ".join(t.text for t in tokens),
        tokens=tokens,
        tables=[],
        tokens_sha256=compute_tokens_sha256(tokens),
        image_path=None,
    )
    pages = [page1]
    for p_idx in range(2, 2 + extra_pages):
        p_tokens = [
            PageToken(token_id=f"p{p_idx}_t0000", text="(in", bbox_norm=(0.1, 0.1, 0.15, 0.13)),
            PageToken(
                token_id=f"p{p_idx}_t0001", text="millions)", bbox_norm=(0.16, 0.1, 0.28, 0.13)
            ),
            PageToken(token_id=f"p{p_idx}_t0002", text="98.4", bbox_norm=(0.1, 0.2, 0.18, 0.23)),
        ]
        pages.append(
            ParsedPage(
                page_num=p_idx,
                width_pt=612.0,
                height_pt=792.0,
                rotation_applied=0,
                ocr_used=ocr_used,
                ocr_confidence=ocr_confidence,
                text=" ".join(t.text for t in p_tokens),
                tokens=p_tokens,
                tables=[],
                tokens_sha256=compute_tokens_sha256(p_tokens),
                image_path=None,
            )
        )
    return ParsedDocument(
        doc_id="f" * 64,
        mime_type="application/pdf",
        page_count=len(pages),
        pages=pages,
        cache_path=None,
    )


def test_verify_numbers_currency_and_accounting_parentheses() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="$", bbox_norm=(0.10, 0.10, 0.11, 0.13)),
        PageToken(token_id="p1_t0001", text="1,234.50", bbox_norm=(0.115, 0.10, 0.20, 0.13)),
        PageToken(token_id="p1_t0002", text="(1,234.50)", bbox_norm=(0.10, 0.20, 0.22, 0.23)),
        PageToken(token_id="p1_t0003", text="($987.25)", bbox_norm=(0.10, 0.26, 0.22, 0.29)),
        PageToken(token_id="p1_t0004", text="$(42.10)", bbox_norm=(0.10, 0.32, 0.20, 0.35)),
        PageToken(token_id="p1_t0005", text="\u2212310.00", bbox_norm=(0.10, 0.38, 0.20, 0.41)),
        PageToken(token_id="p1_t0006", text="(", bbox_norm=(0.10, 0.44, 0.11, 0.47)),
        PageToken(token_id="p1_t0007", text="55.25", bbox_norm=(0.115, 0.44, 0.18, 0.47)),
        PageToken(token_id="p1_t0008", text=")", bbox_norm=(0.185, 0.44, 0.195, 0.47)),
        PageToken(token_id="p1_t0009", text="750.00", bbox_norm=(0.10, 0.50, 0.18, 0.53)),
        PageToken(token_id="p1_t0010", text="USD", bbox_norm=(0.185, 0.50, 0.24, 0.53)),
    ]
    doc = _make_doc(tokens)

    candidates = [
        FieldCandidate(
            field_path="gross_total",
            value=1234.5,
            value_type="currency",
            currency="usd",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0001"], source_quote="$1,234.50"),
        ),
        FieldCandidate(
            field_path="acct_parens",
            value=Decimal("-1234.50"),
            value_type="number",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0002"], source_quote="(1,234.50)"),
        ),
        FieldCandidate(
            field_path="acct_curr_inside",
            value="-987.25",
            value_type="currency",
            currency="USD",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0003"], source_quote="($987.25)"),
        ),
        FieldCandidate(
            field_path="acct_curr_outside",
            value=Decimal("-42.10"),
            value_type="currency",
            currency="USD",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0004"], source_quote="$(42.10)"),
        ),
        FieldCandidate(
            field_path="unicode_minus",
            value="-310.00",
            value_type="number",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0005"], source_quote="\u2212310.00"),
        ),
        FieldCandidate(
            field_path="split_parens",
            value=Decimal("-55.25"),
            value_type="number",
            citation=TokenCitation(
                page_num=1, token_ids=["p1_t0006", "p1_t0007", "p1_t0008"], source_quote="( 55.25 )"
            ),
        ),
        FieldCandidate(
            field_path="trailing_curr",
            value="750.00",
            value_type="currency",
            currency="USD",
            citation=TokenCitation(
                page_num=1, token_ids=["p1_t0009", "p1_t0010"], source_quote="750.00 USD"
            ),
        ),
    ]

    report = verify_extraction(doc, candidates)
    assert report.rejected == []
    assert [v.value_normalized for v in report.verified] == [
        NormalizedNumeric(
            amount_minor_units=123450, currency="USD", scale_factor=1, raw_numeric="1234.5"
        ),
        NormalizedNumeric(
            amount_minor_units=-123450, currency=None, scale_factor=1, raw_numeric="-1234.50"
        ),
        NormalizedNumeric(
            amount_minor_units=-98725, currency="USD", scale_factor=1, raw_numeric="-987.25"
        ),
        NormalizedNumeric(
            amount_minor_units=-4210, currency="USD", scale_factor=1, raw_numeric="-42.10"
        ),
        NormalizedNumeric(
            amount_minor_units=-31000, currency=None, scale_factor=1, raw_numeric="-310.00"
        ),
        NormalizedNumeric(
            amount_minor_units=-5525, currency=None, scale_factor=1, raw_numeric="-55.25"
        ),
        NormalizedNumeric(
            amount_minor_units=75000, currency="USD", scale_factor=1, raw_numeric="750.00"
        ),
    ]


@pytest.mark.parametrize(
    ("scale_factor", "scale_words", "expected_minor"),
    [
        (1_000, ["in", "thousands"], 4_520_000),
        (1_000, ["k"], 4_520_000),
        (1_000_000, ["(in", "millions)"], 4_520_000_000),
        (1_000_000, ["MM"], 4_520_000_000),
        (1_000_000_000, ["billions"], 4_520_000_000_000),
        (1_000_000_000, ["bn"], 4_520_000_000_000),
    ],
)
def test_verify_scale_factors_valid_and_cross_page(
    scale_factor: int,
    scale_words: list[str],
    expected_minor: int,
) -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="45.2", bbox_norm=(0.10, 0.30, 0.16, 0.33)),
    ]
    for idx, word in enumerate(scale_words):
        tokens.append(
            PageToken(
                token_id=f"p1_t{idx + 1:04d}",
                text=word,
                bbox_norm=(0.10 + idx * 0.10, 0.05, 0.19 + idx * 0.10, 0.08),
            )
        )
    doc = _make_doc(tokens, extra_pages=1)

    scale_ids = [f"p1_t{idx + 1:04d}" for idx in range(len(scale_words))]
    scale_quote = " ".join(scale_words)
    cand = FieldCandidate(
        field_path="scaled_metric",
        value="45.2",
        value_type="currency",
        currency="USD",
        scale_factor=scale_factor,
        scale_citation=TokenCitation(page_num=1, token_ids=scale_ids, source_quote=scale_quote),
        citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="45.2"),
    )
    report = verify_extraction(doc, [cand])
    assert report.rejected == []
    assert len(report.verified) == 1
    assert report.verified[0].value_normalized == NormalizedNumeric(
        amount_minor_units=expected_minor,
        currency="USD",
        scale_factor=scale_factor,
        raw_numeric="45.2",
    )

    # Cross-page scale citation: page 1 header scales figure on page 2
    if scale_factor == 1_000_000:
        cross_page_cand = FieldCandidate(
            field_path="page2_metric",
            value="98.4",
            value_type="number",
            scale_factor=1_000_000,
            scale_citation=TokenCitation(page_num=1, token_ids=scale_ids, source_quote=scale_quote),
            citation=TokenCitation(page_num=2, token_ids=["p2_t0002"], source_quote="98.4"),
        )
        cross_report = verify_extraction(doc, [cross_page_cand])
        assert cross_report.rejected == []
        assert len(cross_report.verified) == 1


def test_verify_scale_unverified_traps() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="45.2", bbox_norm=(0.10, 0.10, 0.18, 0.13)),
        PageToken(token_id="p1_t0001", text="thousands", bbox_norm=(0.20, 0.10, 0.30, 0.13)),
        PageToken(token_id="p1_t0002", text="Consolidated", bbox_norm=(0.32, 0.10, 0.45, 0.13)),
        PageToken(token_id="p1_t0003", text="millions", bbox_norm=(0.46, 0.10, 0.56, 0.13)),
    ]
    doc = _make_doc(tokens)

    candidates = [
        FieldCandidate(
            field_path="missing_scale_cit",
            value="45.2",
            value_type="number",
            scale_factor=1_000_000,
            scale_citation=None,
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="45.2"),
        ),
        FieldCandidate(
            field_path="wrong_scale_word",
            value="45.2",
            value_type="number",
            scale_factor=1_000_000,
            scale_citation=TokenCitation(
                page_num=1, token_ids=["p1_t0001"], source_quote="thousands"
            ),
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="45.2"),
        ),
        FieldCandidate(
            field_path="non_scale_header",
            value="45.2",
            value_type="number",
            scale_factor=1_000_000,
            scale_citation=TokenCitation(
                page_num=1, token_ids=["p1_t0002"], source_quote="Consolidated"
            ),
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="45.2"),
        ),
        FieldCandidate(
            field_path="unknown_scale_tok",
            value="45.2",
            value_type="number",
            scale_factor=1_000,
            scale_citation=TokenCitation(
                page_num=1, token_ids=["p1_t9999"], source_quote="thousands"
            ),
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="45.2"),
        ),
        FieldCandidate(
            field_path="oob_scale_page",
            value="45.2",
            value_type="number",
            scale_factor=1_000_000,
            scale_citation=TokenCitation(
                page_num=9, token_ids=["p9_t0000"], source_quote="millions"
            ),
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="45.2"),
        ),
        FieldCandidate(
            field_path="mismatched_scale_quote",
            value="45.2",
            value_type="number",
            scale_factor=1_000_000,
            scale_citation=TokenCitation(
                page_num=1, token_ids=["p1_t0003"], source_quote="billions"
            ),
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="45.2"),
        ),
        FieldCandidate(
            field_path="unsupported_scale_factor",
            value="45.2",
            value_type="number",
            scale_factor=500,
            scale_citation=TokenCitation(
                page_num=1, token_ids=["p1_t0003"], source_quote="millions"
            ),
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="45.2"),
        ),
    ]

    report = verify_extraction(doc, candidates)
    assert report.verified == []
    assert [r.reason_code for r in report.rejected] == [ReasonCode.SCALE_UNVERIFIED] * len(
        candidates
    )


def test_verify_dates_and_locale_ambiguity() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="2026-03-15", bbox_norm=(0.1, 0.1, 0.2, 0.13)),
        PageToken(token_id="p1_t0001", text="05/06/2026", bbox_norm=(0.1, 0.2, 0.2, 0.23)),
        PageToken(token_id="p1_t0002", text="25/04/2026", bbox_norm=(0.1, 0.3, 0.2, 0.33)),
        PageToken(token_id="p1_t0003", text="15", bbox_norm=(0.1, 0.4, 0.13, 0.43)),
        PageToken(token_id="p1_t0004", text="Jan", bbox_norm=(0.14, 0.4, 0.18, 0.43)),
        PageToken(token_id="p1_t0005", text="2026", bbox_norm=(0.19, 0.4, 0.24, 0.43)),
        PageToken(token_id="p1_t0006", text="05/05/2026", bbox_norm=(0.1, 0.5, 0.2, 0.53)),
        PageToken(token_id="p1_t0007", text="January", bbox_norm=(0.1, 0.6, 0.18, 0.63)),
        PageToken(token_id="p1_t0008", text="15th,", bbox_norm=(0.19, 0.6, 0.24, 0.63)),
        PageToken(token_id="p1_t0009", text="2026", bbox_norm=(0.25, 0.6, 0.30, 0.63)),
        PageToken(token_id="p1_t0010", text="04/25/2026", bbox_norm=(0.1, 0.7, 0.2, 0.73)),
    ]
    doc = _make_doc(tokens)

    candidates = [
        FieldCandidate(
            field_path="iso_date",
            value="2026-03-15",
            value_type="date",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="2026-03-15"),
        ),
        FieldCandidate(
            field_path="ambig_date",
            value="05/06/2026",
            value_type="date",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0001"], source_quote="05/06/2026"),
        ),
        FieldCandidate(
            field_path="unambig_dmy",
            value="2026-04-25",
            value_type="date",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0002"], source_quote="25/04/2026"),
        ),
        FieldCandidate(
            field_path="named_date",
            value="2026-01-15",
            value_type="date",
            citation=TokenCitation(
                page_num=1,
                token_ids=["p1_t0003", "p1_t0004", "p1_t0005"],
                source_quote="15 Jan 2026",
            ),
        ),
        FieldCandidate(
            field_path="equal_day_month",
            value="2026-05-05",
            value_type="date",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0006"], source_quote="05/05/2026"),
        ),
        FieldCandidate(
            field_path="ordinal_named_date",
            value="2026-01-15",
            value_type="date",
            citation=TokenCitation(
                page_num=1,
                token_ids=["p1_t0007", "p1_t0008", "p1_t0009"],
                source_quote="January 15th, 2026",
            ),
        ),
        FieldCandidate(
            field_path="unambig_mdy",
            value="2026-04-25",
            value_type="date",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0010"], source_quote="04/25/2026"),
        ),
    ]
    report_none = verify_extraction(doc, candidates, locale_hint=None)
    assert [v.field_path for v in report_none.verified] == [
        "iso_date",
        "unambig_dmy",
        "named_date",
        "equal_day_month",
        "ordinal_named_date",
        "unambig_mdy",
    ]
    assert [r.reason_code for r in report_none.rejected] == [ReasonCode.DATE_AMBIGUOUS]

    # Unknown locale_hint still leaves 05/06/2026 ambiguous
    report_unknown = verify_extraction(doc, [candidates[1]], locale_hint="xx_YY")
    assert report_unknown.rejected[0].reason_code == ReasonCode.DATE_AMBIGUOUS

    # With en_US -> 05/06/2026 is May 6 (2026-05-06)
    us_cand = FieldCandidate(
        field_path="ambig_us",
        value="2026-05-06",
        value_type="date",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0001"], source_quote="05/06/2026"),
    )
    report_us = verify_extraction(doc, [us_cand], locale_hint="en_US")
    assert len(report_us.verified) == 1
    assert report_us.verified[0].value_normalized == "2026-05-06"

    # With en_GB / de_DE -> 05/06/2026 is June 5 (2026-06-05), so 2026-05-06 mismatches
    for eu_locale in ("en_GB", "de_DE", "eu"):
        gb_cand = FieldCandidate(
            field_path="ambig_gb",
            value="2026-06-05",
            value_type="date",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0001"], source_quote="05/06/2026"),
        )
        report_gb = verify_extraction(doc, [gb_cand], locale_hint=eu_locale)
        assert report_gb.verified[0].value_normalized == "2026-06-05"

        report_gb_mismatch = verify_extraction(doc, [us_cand], locale_hint=eu_locale)
        assert report_gb_mismatch.rejected[0].reason_code == ReasonCode.VALUE_MISMATCH


def test_verify_ocr_fuzzy_and_digit_guard_and_low_confidence() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="Northwind", bbox_norm=(0.1, 0.1, 0.2, 0.13)),
        PageToken(token_id="p1_t0001", text="L0gistics", bbox_norm=(0.21, 0.1, 0.3, 0.13)),
        PageToken(token_id="p1_t0002", text="REF-1001", bbox_norm=(0.1, 0.2, 0.2, 0.23)),
        PageToken(token_id="p1_t0003", text="DOC-20260001", bbox_norm=(0.1, 0.25, 0.25, 0.28)),
        PageToken(token_id="p1_t0004", text="1234.50", bbox_norm=(0.1, 0.3, 0.2, 0.33)),
        PageToken(token_id="p1_t0005", text="2026-04-10", bbox_norm=(0.1, 0.35, 0.2, 0.38)),
        PageToken(token_id="p1_t0006", text="$99.00", bbox_norm=(0.1, 0.4, 0.2, 0.43)),
        PageToken(token_id="p1_t0007", text="Verified", bbox_norm=(0.1, 0.45, 0.2, 0.48)),
        PageToken(token_id="p1_t0008", text="Alpha", bbox_norm=(0.1, 0.5, 0.2, 0.53)),
    ]

    # Confirm DOC-20260001 vs DOC-20260002 actually exceeds 90% RapidFuzz similarity
    assert fuzz.ratio("doc-20260001", "doc-20260002") >= 90.0

    non_ocr_doc = _make_doc(tokens, ocr_used=False)
    high_ocr_doc = _make_doc(tokens, ocr_used=True, ocr_confidence=88.0)
    low_ocr_doc = _make_doc(tokens, ocr_used=True, ocr_confidence=45.0)
    none_conf_ocr_doc = _make_doc(tokens, ocr_used=True, ocr_confidence=None)

    fuzzy_cand = FieldCandidate(
        field_path="org_name",
        value="Northwind Logistics",
        value_type="string",
        citation=TokenCitation(
            page_num=1,
            token_ids=["p1_t0000", "p1_t0001"],
            source_quote="Northwind L0gistics",
        ),
    )
    ref_digit_cand = FieldCandidate(
        field_path="ref_id",
        value="REF-1002",
        value_type="string",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0002"], source_quote="REF-1001"),
    )
    high_ratio_digit_cand = FieldCandidate(
        field_path="doc_ref",
        value="DOC-20260002",
        value_type="string",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0003"], source_quote="DOC-20260001"),
    )
    num_cand = FieldCandidate(
        field_path="total_num",
        value=1234.5,
        value_type="number",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0004"], source_quote="1234.50"),
    )
    date_cand = FieldCandidate(
        field_path="doc_date",
        value="2026-04-10",
        value_type="date",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0005"], source_quote="2026-04-10"),
    )
    curr_cand = FieldCandidate(
        field_path="fee_amt",
        value=99.0,
        value_type="currency",
        currency="USD",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0006"], source_quote="$99.00"),
    )
    exact_str_cand = FieldCandidate(
        field_path="status_str",
        value="Verified",
        value_type="string",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0007"], source_quote="Verified"),
    )
    bad_str_cand = FieldCandidate(
        field_path="mismatch_str",
        value="Completely Different",
        value_type="string",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0008"], source_quote="Alpha"),
    )
    partial_quote_cand = FieldCandidate(
        field_path="partial_quote",
        value="Alpha",
        value_type="string",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0008"], source_quote="Alpah"),
    )

    # Non-OCR page must reject fuzzy string mismatch with VALUE_MISMATCH
    res_non_ocr = verify_extraction(non_ocr_doc, [fuzzy_cand])
    assert res_non_ocr.rejected[0].reason_code == ReasonCode.VALUE_MISMATCH

    # High-confidence OCR allows fuzzy non-digit string, blocks ANY digit mismatch even >= 90%
    res_high_ocr = verify_extraction(
        high_ocr_doc, [fuzzy_cand, ref_digit_cand, high_ratio_digit_cand]
    )
    assert len(res_high_ocr.verified) == 1
    assert res_high_ocr.verified[0].match_method == "ocr_fuzzy"
    assert res_high_ocr.verified[0].match_score >= 90.0
    assert res_high_ocr.verified[0].bbox_norm == (0.1, 0.1, 0.3, 0.13)
    assert [r.field_path for r in res_high_ocr.rejected] == ["ref_id", "doc_ref"]
    assert all(r.reason_code == ReasonCode.VALUE_MISMATCH for r in res_high_ocr.rejected)

    # Low-confidence OCR (< 60 or None) routes number/currency/date/unmatched string/partial quote
    res_low_ocr = verify_extraction(
        low_ocr_doc,
        [num_cand, date_cand, curr_cand, exact_str_cand, bad_str_cand, partial_quote_cand],
    )
    assert [v.field_path for v in res_low_ocr.verified] == ["status_str"]
    low_rej = {r.field_path: r.reason_code for r in res_low_ocr.rejected}
    assert low_rej == {
        "total_num": ReasonCode.OCR_LOW_CONFIDENCE,
        "doc_date": ReasonCode.OCR_LOW_CONFIDENCE,
        "fee_amt": ReasonCode.OCR_LOW_CONFIDENCE,
        "mismatch_str": ReasonCode.OCR_LOW_CONFIDENCE,
        "partial_quote": ReasonCode.OCR_LOW_CONFIDENCE,
    }

    res_none_conf = verify_extraction(none_conf_ocr_doc, [num_cand])
    assert res_none_conf.rejected[0].reason_code == ReasonCode.OCR_LOW_CONFIDENCE


def test_verify_all_reason_codes_and_adversarial_citations() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="Alpha", bbox_norm=(0.10, 0.10, 0.18, 0.13)),
        PageToken(token_id="p1_t0001", text="Near", bbox_norm=(0.185, 0.10, 0.20, 0.13)),
        PageToken(token_id="p1_t0002", text="Far", bbox_norm=(0.50, 0.10, 0.58, 0.13)),
        PageToken(token_id="p1_t0003", text="€500.00", bbox_norm=(0.10, 0.20, 0.20, 0.23)),
        PageToken(token_id="p1_t0004", text="2026-03-15", bbox_norm=(0.10, 0.30, 0.20, 0.33)),
    ]
    doc = _make_doc(tokens, extra_pages=1)

    candidates = [
        FieldCandidate(
            field_path="refused_field",
            value=None,
            value_type="string",
            status="refused",
            refusal_reason="Illegible text",
        ),
        FieldCandidate.model_construct(
            field_path="bad_status_schema",
            value="Alpha",
            value_type="string",
            currency=None,
            scale_factor=1,
            scale_citation=None,
            status="unknown",
            refusal_reason=None,
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="Alpha"),
        ),
        FieldCandidate(
            field_path="missing_val_schema",
            value=None,
            value_type="string",
            status="extracted",
        ),
        FieldCandidate.model_construct(
            field_path="bool_val_schema",
            value=True,
            value_type="string",
            currency=None,
            scale_factor=1,
            scale_citation=None,
            status="extracted",
            refusal_reason=None,
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="Alpha"),
        ),
        FieldCandidate(
            field_path="empty_str_schema",
            value="   ",
            value_type="string",
        ),
        FieldCandidate(
            field_path="bad_scale_lt1_schema",
            value=10,
            value_type="number",
            scale_factor=0,
        ),
        FieldCandidate(
            field_path="scale_on_str_schema",
            value="Alpha",
            value_type="string",
            scale_factor=1_000,
        ),
        FieldCandidate(
            field_path="bad_currency_schema",
            value=100,
            value_type="currency",
            currency="US1",
        ),
        FieldCandidate.model_construct(
            field_path="bad_type_schema",
            value="true",
            value_type="boolean",
            currency=None,
            scale_factor=1,
            scale_citation=None,
            status="extracted",
            refusal_reason=None,
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="Alpha"),
        ),
        FieldCandidate(
            field_path="bad_num_schema",
            value="not-a-number",
            value_type="number",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="Alpha"),
        ),
        FieldCandidate(
            field_path="nan_num_schema",
            value=float("nan"),
            value_type="number",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="Alpha"),
        ),
        FieldCandidate(
            field_path="non_str_date_schema",
            value=20260315,
            value_type="date",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0004"], source_quote="2026-03-15"),
        ),
        FieldCandidate(
            field_path="bad_date_schema",
            value="2026-02-30",
            value_type="date",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0004"], source_quote="2026-03-15"),
        ),
        FieldCandidate(
            field_path="no_cit",
            value="Alpha",
            value_type="string",
            citation=None,
        ),
        FieldCandidate.model_construct(
            field_path="zero_page_cit",
            value="Alpha",
            value_type="string",
            currency=None,
            scale_factor=1,
            scale_citation=None,
            status="extracted",
            refusal_reason=None,
            citation=TokenCitation.model_construct(
                page_num=0, token_ids=["p1_t0000"], source_quote="Alpha"
            ),
        ),
        FieldCandidate(
            field_path="oob_page_cit",
            value="Alpha",
            value_type="string",
            citation=TokenCitation(page_num=9, token_ids=["p9_t0000"], source_quote="Alpha"),
        ),
        FieldCandidate(
            field_path="empty_tok_cit",
            value="Alpha",
            value_type="string",
            citation=TokenCitation(page_num=1, token_ids=[], source_quote="Alpha"),
        ),
        FieldCandidate(
            field_path="unknown_tok",
            value="Alpha",
            value_type="string",
            citation=TokenCitation(page_num=1, token_ids=["p1_t9999"], source_quote="Alpha"),
        ),
        FieldCandidate(
            field_path="cross_page_tok_id",
            value="(in",
            value_type="string",
            citation=TokenCitation(page_num=1, token_ids=["p2_t0000"], source_quote="(in"),
        ),
        FieldCandidate(
            field_path="shifted_wrong_tok",
            value="Alpha",
            value_type="string",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0001"], source_quote="Alpha"),
        ),
        FieldCandidate(
            field_path="shifted_matched_quote_wrong_val",
            value="Alpha",
            value_type="string",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0001"], source_quote="Near"),
        ),
        FieldCandidate(
            field_path="fabricated_quote",
            value="Alpha",
            value_type="string",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="Beta"),
        ),
        FieldCandidate(
            field_path="empty_quote",
            value="Alpha",
            value_type="string",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="   "),
        ),
        FieldCandidate(
            field_path="far_outside_padded_box",
            value="Alpha",
            value_type="string",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="Alpha Far"),
        ),
        FieldCandidate(
            field_path="near_inside_padded_box",
            value="Alpha",
            value_type="string",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="Alpha Near"),
        ),
        FieldCandidate(
            field_path="currency_conflict",
            value=500.0,
            value_type="currency",
            currency="USD",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0003"], source_quote="€500.00"),
        ),
        FieldCandidate(
            field_path="date_mismatch",
            value="2026-03-16",
            value_type="date",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0004"], source_quote="2026-03-15"),
        ),
    ]

    report = verify_extraction(doc, candidates)
    assert [v.field_path for v in report.verified] == ["near_inside_padded_box"]
    got = {r.field_path: r.reason_code for r in report.rejected}
    assert got == {
        "refused_field": ReasonCode.LLM_REFUSED,
        "bad_status_schema": ReasonCode.SCHEMA_INVALID,
        "missing_val_schema": ReasonCode.SCHEMA_INVALID,
        "bool_val_schema": ReasonCode.SCHEMA_INVALID,
        "empty_str_schema": ReasonCode.SCHEMA_INVALID,
        "bad_scale_lt1_schema": ReasonCode.SCHEMA_INVALID,
        "scale_on_str_schema": ReasonCode.SCHEMA_INVALID,
        "bad_currency_schema": ReasonCode.SCHEMA_INVALID,
        "bad_type_schema": ReasonCode.SCHEMA_INVALID,
        "bad_num_schema": ReasonCode.SCHEMA_INVALID,
        "nan_num_schema": ReasonCode.SCHEMA_INVALID,
        "non_str_date_schema": ReasonCode.SCHEMA_INVALID,
        "bad_date_schema": ReasonCode.SCHEMA_INVALID,
        "no_cit": ReasonCode.NO_CITATION,
        "zero_page_cit": ReasonCode.NO_CITATION,
        "oob_page_cit": ReasonCode.NO_CITATION,
        "empty_tok_cit": ReasonCode.NO_CITATION,
        "unknown_tok": ReasonCode.TOKEN_MISMATCH,
        "cross_page_tok_id": ReasonCode.TOKEN_MISMATCH,
        "shifted_wrong_tok": ReasonCode.TOKEN_MISMATCH,
        "shifted_matched_quote_wrong_val": ReasonCode.VALUE_MISMATCH,
        "fabricated_quote": ReasonCode.TOKEN_MISMATCH,
        "empty_quote": ReasonCode.TOKEN_MISMATCH,
        "far_outside_padded_box": ReasonCode.TOKEN_MISMATCH,
        "currency_conflict": ReasonCode.VALUE_MISMATCH,
        "date_mismatch": ReasonCode.VALUE_MISMATCH,
    }


def test_reason_code_llm_error_rejected_field_model() -> None:
    rejected = RejectedField(
        field_path="summary",
        proposed_value=None,
        proposed_citation=None,
        reason_code=ReasonCode.LLM_ERROR,
        reason_detail="Upstream transport timeout",
    )
    roundtrip = RejectedField.model_validate_json(rejected.model_dump_json())
    assert roundtrip.reason_code is ReasonCode.LLM_ERROR


@pytest.mark.parametrize(
    ("locale_hint", "token_text", "candidate_value", "expected_minor"),
    [
        ("de_DE", "1.234,56", "1.234,56", 123456),
        ("de_DE", "1.234,56", Decimal("1234.56"), 123456),
        ("de_DE", "(1.234,56)", "-1234.56", -123456),
        ("es_ES", "1.234.567,89", "1.234.567,89", 123456789),
        ("fr_FR", "99,50", "99,50", 9950),
        ("eu", "250,75", 250.75, 25075),
        ("en_US", "$1,234.56", "$1,234.56", 123456),
        ("en_US", "1,234,567.89", 1234567.89, 123456789),
    ],
)
def test_verify_locale_us_vs_eu_number_formats(
    locale_hint: str,
    token_text: str,
    candidate_value: str | float | Decimal,
    expected_minor: int,
) -> None:
    tokens = [PageToken(token_id="p1_t0000", text=token_text, bbox_norm=(0.1, 0.1, 0.25, 0.13))]
    doc = _make_doc(tokens)
    cand = FieldCandidate(
        field_path="amount",
        value=candidate_value,
        value_type="number",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote=token_text),
    )
    report = verify_extraction(doc, [cand], locale_hint=locale_hint)
    assert report.rejected == []
    assert len(report.verified) == 1
    assert isinstance(report.verified[0].value_normalized, NormalizedNumeric)
    assert report.verified[0].value_normalized.amount_minor_units == expected_minor


def test_format_page_tokens_tokens_sha256_and_padded_box() -> None:
    empty_page = ParsedPage(
        page_num=1,
        width_pt=612.0,
        height_pt=792.0,
        rotation_applied=0,
        ocr_used=False,
        ocr_confidence=None,
        text="",
        tokens=[],
        tables=[],
        tokens_sha256=compute_tokens_sha256([]),
    )
    assert format_page_tokens(empty_page) == ""

    t0 = PageToken(token_id="p1_t0000", text="Total", bbox_norm=(0.10, 0.10, 0.18, 0.12))
    t1 = PageToken(token_id="p1_t0001", text="$50.00", bbox_norm=(0.19, 0.10, 0.28, 0.12))
    t2 = PageToken(token_id="p1_t0002", text="Date", bbox_norm=(0.10, 0.20, 0.18, 0.22))
    t3 = PageToken(token_id="p1_t0003", text="Far", bbox_norm=(0.50, 0.20, 0.58, 0.22))
    page = ParsedPage(
        page_num=1,
        width_pt=612.0,
        height_pt=792.0,
        rotation_applied=0,
        ocr_used=False,
        ocr_confidence=None,
        text="Total $50.00\nDate Far",
        tokens=[t0, t1, t2, t3],
        tables=[],
        tokens_sha256=compute_tokens_sha256([t0, t1, t2, t3]),
    )
    formatted = format_page_tokens(page)
    assert formatted == "[p1_t0000]Total [p1_t0001]$50.00\n[p1_t0002]Date [p1_t0003]Far"

    # SHA-256 determinism & sensitivity
    assert len(page.tokens_sha256) == 64
    assert compute_tokens_sha256([t0, t1]) == compute_tokens_sha256([t0, t1])
    assert compute_tokens_sha256([t0, t1]) != compute_tokens_sha256([t1, t0])
    t0_modified = PageToken(token_id="p1_t0000", text="Totals", bbox_norm=t0.bbox_norm)
    assert compute_tokens_sha256([t0, t1]) != compute_tokens_sha256([t0_modified, t1])

    # Padded box eps=0.015 boundary
    inside = tokens_in_padded_box(page, (0.10, 0.10, 0.225, 0.12), eps=0.015)
    assert [t.token_id for t in inside] == ["p1_t0000", "p1_t0001"]


def test_end_to_end_parse_and_verify_real_pdf_and_html(tmp_path: Path) -> None:
    pdf_path = tmp_path / "statement.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    c.setFont("Helvetica", 12)
    c.drawString(72, 720, "Northwind Entity Summary (in millions)")
    c.drawString(72, 690, "Net Amount: ($1,250.50)")
    c.drawString(72, 660, "Effective Date: 05/06/2026")
    c.save()

    parsed = parse_document(pdf_path, "9" * 64, cache_dir=tmp_path / "cache")
    p1 = parsed.pages[0]

    def _ids_for(*words: str) -> list[str]:
        return [next(t.token_id for t in p1.tokens if t.text == w) for w in words]

    candidates = [
        FieldCandidate(
            field_path="entity_name",
            value="Northwind Entity",
            value_type="string",
            citation=TokenCitation(
                page_num=1,
                token_ids=_ids_for("Northwind", "Entity"),
                source_quote="Northwind Entity",
            ),
        ),
        FieldCandidate(
            field_path="net_amount",
            value="-1250.50",
            value_type="currency",
            currency="USD",
            scale_factor=1_000_000,
            scale_citation=TokenCitation(
                page_num=1,
                token_ids=_ids_for("millions)"),
                source_quote="millions",
            ),
            citation=TokenCitation(
                page_num=1,
                token_ids=_ids_for("($1,250.50)"),
                source_quote="($1,250.50)",
            ),
        ),
        FieldCandidate(
            field_path="effective_date",
            value="2026-06-05",
            value_type="date",
            citation=TokenCitation(
                page_num=1,
                token_ids=_ids_for("05/06/2026"),
                source_quote="05/06/2026",
            ),
        ),
    ]
    report = verify_extraction(parsed, candidates, locale_hint="en_GB")
    assert report.rejected == []
    assert len(report.verified) == 3
    assert report.verified[1].value_normalized == NormalizedNumeric(
        amount_minor_units=-125_050_000_000,
        currency="USD",
        scale_factor=1_000_000,
        raw_numeric="-1250.50",
    )
    assert report.verified[2].value_normalized == "2026-06-05"


def test_verify_sign_before_currency_and_eu_three_decimal_dot() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="-$1,234.50", bbox_norm=(0.1, 0.1, 0.2, 0.13)),
        PageToken(token_id="p1_t0001", text="-€500.00", bbox_norm=(0.1, 0.2, 0.2, 0.23)),
        PageToken(token_id="p1_t0002", text="-USD", bbox_norm=(0.1, 0.3, 0.16, 0.33)),
        PageToken(token_id="p1_t0003", text="100.00", bbox_norm=(0.17, 0.3, 0.25, 0.33)),
        PageToken(token_id="p1_t0004", text="+$50.00", bbox_norm=(0.1, 0.4, 0.2, 0.43)),
        PageToken(token_id="p1_t0005", text="0.125", bbox_norm=(0.1, 0.5, 0.2, 0.53)),
        PageToken(token_id="p1_t0006", text="1.234", bbox_norm=(0.1, 0.6, 0.2, 0.63)),
    ]
    doc = _make_doc(tokens)

    cands_us = [
        FieldCandidate(
            field_path="neg_usd",
            value="-1234.50",
            value_type="currency",
            currency="USD",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="-$1,234.50"),
        ),
        FieldCandidate(
            field_path="neg_eur",
            value=-500.0,
            value_type="currency",
            currency="EUR",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0001"], source_quote="-€500.00"),
        ),
        FieldCandidate(
            field_path="neg_code",
            value=Decimal("-100.00"),
            value_type="currency",
            currency="USD",
            citation=TokenCitation(
                page_num=1, token_ids=["p1_t0002", "p1_t0003"], source_quote="-USD 100.00"
            ),
        ),
        FieldCandidate(
            field_path="plus_usd",
            value="50.00",
            value_type="currency",
            currency="USD",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0004"], source_quote="+$50.00"),
        ),
    ]
    rep_us = verify_extraction(doc, cands_us)
    assert rep_us.rejected == []
    assert [v.value_normalized.amount_minor_units for v in rep_us.verified] == [
        -123450,
        -50000,
        -10000,
        5000,
    ]

    # EU mode: "0.125" must remain 0.125 (not 125), while "1.234" parses as 1234
    eu_cands = [
        FieldCandidate(
            field_path="small_decimal",
            value=Decimal("0.125"),
            value_type="number",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0005"], source_quote="0.125"),
        ),
        FieldCandidate(
            field_path="grouped_thousands",
            value=1234,
            value_type="number",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0006"], source_quote="1.234"),
        ),
    ]
    rep_eu = verify_extraction(doc, eu_cands, locale_hint="de_DE")
    assert rep_eu.rejected == []
    assert rep_eu.verified[0].value_normalized == NormalizedNumeric(
        amount_minor_units=12, currency=None, scale_factor=1, raw_numeric="0.125"
    )
    assert rep_eu.verified[1].value_normalized == NormalizedNumeric(
        amount_minor_units=123400, currency=None, scale_factor=1, raw_numeric="1234"
    )


def test_verify_scale_000_header_vs_comma_number_and_empty_scale_quote() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="45.2", bbox_norm=(0.1, 0.1, 0.2, 0.13)),
        PageToken(token_id="p1_t0001", text="$10,000", bbox_norm=(0.1, 0.2, 0.2, 0.23)),
        PageToken(token_id="p1_t0002", text="($000)", bbox_norm=(0.1, 0.3, 0.2, 0.33)),
        PageToken(token_id="p1_t0003", text="in", bbox_norm=(0.1, 0.4, 0.13, 0.43)),
        PageToken(token_id="p1_t0004", text="000s", bbox_norm=(0.14, 0.4, 0.2, 0.43)),
    ]
    doc = _make_doc(tokens)

    bad_comma_scale = FieldCandidate(
        field_path="comma_trap",
        value="45.2",
        value_type="number",
        scale_factor=1_000,
        scale_citation=TokenCitation(page_num=1, token_ids=["p1_t0001"], source_quote="$10,000"),
        citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="45.2"),
    )
    empty_quote_scale = FieldCandidate(
        field_path="empty_scale_quote",
        value="45.2",
        value_type="number",
        scale_factor=1_000,
        scale_citation=TokenCitation(page_num=1, token_ids=["p1_t0002"], source_quote="   "),
        citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="45.2"),
    )
    valid_dollar_000 = FieldCandidate(
        field_path="valid_000",
        value="45.2",
        value_type="number",
        scale_factor=1_000,
        scale_citation=TokenCitation(page_num=1, token_ids=["p1_t0002"], source_quote="($000)"),
        citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="45.2"),
    )
    valid_000s = FieldCandidate(
        field_path="valid_000s",
        value="45.2",
        value_type="number",
        scale_factor=1_000,
        scale_citation=TokenCitation(
            page_num=1, token_ids=["p1_t0003", "p1_t0004"], source_quote="in 000s"
        ),
        citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="45.2"),
    )

    rep = verify_extraction(doc, [bad_comma_scale, empty_quote_scale, valid_dollar_000, valid_000s])
    assert [v.field_path for v in rep.verified] == ["valid_000", "valid_000s"]
    assert [r.field_path for r in rep.rejected] == ["comma_trap", "empty_scale_quote"]
    assert all(r.reason_code == ReasonCode.SCALE_UNVERIFIED for r in rep.rejected)


def test_verify_ocr_fuzzy_blocks_dropped_standalone_number() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="Building", bbox_norm=(0.1, 0.1, 0.2, 0.13)),
        PageToken(token_id="p1_t0001", text="9", bbox_norm=(0.21, 0.1, 0.23, 0.13)),
        PageToken(token_id="p1_t0002", text="Annex", bbox_norm=(0.24, 0.1, 0.34, 0.13)),
    ]
    doc = _make_doc(tokens, ocr_used=True, ocr_confidence=88.0)
    cand = FieldCandidate(
        field_path="location",
        value="Building Annex",
        value_type="string",
        citation=TokenCitation(
            page_num=1,
            token_ids=["p1_t0000", "p1_t0001", "p1_t0002"],
            source_quote="Building 9 Annex",
        ),
    )
    assert fuzz.ratio("building annex", "building 9 annex") >= 90.0
    rep = verify_extraction(doc, [cand])
    assert rep.verified == []
    assert rep.rejected[0].reason_code == ReasonCode.VALUE_MISMATCH


def test_verify_compact_split_date_tokens_and_dmy_ordinals() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="05", bbox_norm=(0.1, 0.1, 0.13, 0.13)),
        PageToken(token_id="p1_t0001", text="/", bbox_norm=(0.13, 0.1, 0.14, 0.13)),
        PageToken(token_id="p1_t0002", text="06", bbox_norm=(0.14, 0.1, 0.17, 0.13)),
        PageToken(token_id="p1_t0003", text="/", bbox_norm=(0.17, 0.1, 0.18, 0.13)),
        PageToken(token_id="p1_t0004", text="2026", bbox_norm=(0.18, 0.1, 0.24, 0.13)),
        PageToken(token_id="p1_t0005", text="15th", bbox_norm=(0.1, 0.2, 0.15, 0.23)),
        PageToken(token_id="p1_t0006", text="Jan", bbox_norm=(0.16, 0.2, 0.20, 0.23)),
        PageToken(token_id="p1_t0007", text="2026", bbox_norm=(0.21, 0.2, 0.26, 0.23)),
    ]
    doc = _make_doc(tokens)

    split_cand = FieldCandidate(
        field_path="split_date",
        value="2026-06-05",
        value_type="date",
        citation=TokenCitation(
            page_num=1,
            token_ids=["p1_t0000", "p1_t0001", "p1_t0002", "p1_t0003", "p1_t0004"],
            source_quote="05/06/2026",
        ),
    )
    dmy_ord_cand = FieldCandidate(
        field_path="dmy_ordinal",
        value="2026-01-15",
        value_type="date",
        citation=TokenCitation(
            page_num=1,
            token_ids=["p1_t0005", "p1_t0006", "p1_t0007"],
            source_quote="15th Jan 2026",
        ),
    )

    rep_ambig = verify_extraction(doc, [split_cand, dmy_ord_cand], locale_hint=None)
    assert [v.field_path for v in rep_ambig.verified] == ["dmy_ordinal"]
    assert rep_ambig.verified[0].value_normalized == "2026-01-15"
    assert [r.reason_code for r in rep_ambig.rejected] == [ReasonCode.DATE_AMBIGUOUS]

    rep_gb = verify_extraction(doc, [split_cand], locale_hint="en_GB")
    assert rep_gb.rejected == []
    assert rep_gb.verified[0].value_normalized == "2026-06-05"


def test_verify_mdy_dotted_dashed_and_duplicate_token_ids() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="Jan.", bbox_norm=(0.1, 0.1, 0.15, 0.13)),
        PageToken(token_id="p1_t0001", text="15,", bbox_norm=(0.16, 0.1, 0.20, 0.13)),
        PageToken(token_id="p1_t0002", text="2026", bbox_norm=(0.21, 0.1, 0.26, 0.13)),
        PageToken(token_id="p1_t0003", text="Jan-15-2026", bbox_norm=(0.1, 0.2, 0.25, 0.23)),
        PageToken(token_id="p1_t0004", text="Alpha", bbox_norm=(0.1, 0.3, 0.18, 0.33)),
    ]
    doc = _make_doc(tokens)

    cands = [
        FieldCandidate(
            field_path="dotted_mdy",
            value="2026-01-15",
            value_type="date",
            citation=TokenCitation(
                page_num=1,
                token_ids=["p1_t0000", "p1_t0001", "p1_t0002"],
                source_quote="Jan. 15, 2026",
            ),
        ),
        FieldCandidate(
            field_path="dashed_mdy",
            value="2026-01-15",
            value_type="date",
            citation=TokenCitation(
                page_num=1,
                token_ids=["p1_t0003"],
                source_quote="Jan-15-2026",
            ),
        ),
        FieldCandidate(
            field_path="dup_toks",
            value="Alpha",
            value_type="string",
            citation=TokenCitation(
                page_num=1,
                token_ids=["p1_t0004", "p1_t0004"],
                source_quote="Alpha",
            ),
        ),
    ]
    rep = verify_extraction(doc, cands)
    assert rep.rejected == []
    assert [v.value_normalized for v in rep.verified] == ["2026-01-15", "2026-01-15", "Alpha"]
    assert rep.verified[2].token_ids == ["p1_t0004"]


def test_verify_strict_comma_grouping_and_source_quote_conflicts() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="12,34", bbox_norm=(0.1, 0.1, 0.18, 0.13)),
        PageToken(token_id="p1_t0001", text="€", bbox_norm=(0.085, 0.2, 0.095, 0.23)),
        PageToken(token_id="p1_t0002", text="1,234.50", bbox_norm=(0.10, 0.2, 0.20, 0.23)),
        PageToken(token_id="p1_t0003", text="-", bbox_norm=(0.085, 0.3, 0.095, 0.33)),
        PageToken(token_id="p1_t0004", text="500.00", bbox_norm=(0.10, 0.3, 0.18, 0.33)),
    ]
    doc = _make_doc(tokens)

    unhinted_eu_comma = FieldCandidate(
        field_path="bad_comma",
        value=1234,
        value_type="number",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="12,34"),
    )
    quote_currency_conflict = FieldCandidate(
        field_path="quote_curr_conflict",
        value=1234.50,
        value_type="currency",
        currency="USD",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0002"], source_quote="€1,234.50"),
    )
    quote_sign_conflict = FieldCandidate(
        field_path="quote_sign_conflict",
        value=500.00,
        value_type="number",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0004"], source_quote="-500.00"),
    )

    rep = verify_extraction(doc, [unhinted_eu_comma, quote_currency_conflict, quote_sign_conflict])
    assert rep.verified == []
    assert [r.reason_code for r in rep.rejected] == [
        ReasonCode.VALUE_MISMATCH,
        ReasonCode.VALUE_MISMATCH,
        ReasonCode.VALUE_MISMATCH,
    ]


def test_verify_cross_page_scale_citation_low_ocr_confidence() -> None:
    page1 = ParsedPage(
        page_num=1,
        width_pt=612.0,
        height_pt=792.0,
        rotation_applied=0,
        ocr_used=False,
        ocr_confidence=None,
        text="45.2",
        tokens=[PageToken(token_id="p1_t0000", text="45.2", bbox_norm=(0.1, 0.1, 0.2, 0.13))],
        tables=[],
        tokens_sha256="a" * 64,
    )
    page2_tokens = [
        PageToken(token_id="p2_t0000", text="millions", bbox_norm=(0.1, 0.1, 0.2, 0.13))
    ]
    page2 = ParsedPage(
        page_num=2,
        width_pt=612.0,
        height_pt=792.0,
        rotation_applied=0,
        ocr_used=True,
        ocr_confidence=42.0,
        text="millions",
        tokens=page2_tokens,
        tables=[],
        tokens_sha256=compute_tokens_sha256(page2_tokens),
    )
    doc = ParsedDocument(
        doc_id="b" * 64,
        mime_type="application/pdf",
        page_count=2,
        pages=[page1, page2],
    )
    cand = FieldCandidate(
        field_path="scaled_amt",
        value="45.2",
        value_type="number",
        scale_factor=1_000_000,
        scale_citation=TokenCitation(page_num=2, token_ids=["p2_t0000"], source_quote="millions"),
        citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="45.2"),
    )
    rep = verify_extraction(doc, [cand])
    assert rep.verified == []
    assert rep.rejected[0].reason_code == ReasonCode.OCR_LOW_CONFIDENCE


def test_verify_sentence_final_whole_currency_period() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="$1,250.", bbox_norm=(0.1, 0.1, 0.2, 0.13)),
        PageToken(token_id="p1_t0001", text=".", bbox_norm=(0.21, 0.1, 0.22, 0.13)),
    ]
    doc = _make_doc(tokens)

    valid_cand = FieldCandidate(
        field_path="sentence_end_amount",
        value=1250,
        value_type="currency",
        currency="USD",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="$1,250."),
    )
    lone_dot_cand = FieldCandidate(
        field_path="lone_dot",
        value=0,
        value_type="number",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0001"], source_quote="."),
    )
    rep = verify_extraction(doc, [valid_cand, lone_dot_cand])
    assert len(rep.verified) == 1
    assert rep.verified[0].value_normalized == NormalizedNumeric(
        amount_minor_units=125000, currency="USD", scale_factor=1, raw_numeric="1250"
    )
    assert [r.reason_code for r in rep.rejected] == [ReasonCode.VALUE_MISMATCH]


def test_verify_mixed_punctuation_three_plus_token_spans_and_bare_eu_locales() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="$", bbox_norm=(0.10, 0.10, 0.11, 0.13)),
        PageToken(token_id="p1_t0001", text="1,234.50", bbox_norm=(0.115, 0.10, 0.20, 0.13)),
        PageToken(token_id="p1_t0002", text="USD", bbox_norm=(0.21, 0.10, 0.26, 0.13)),
        PageToken(token_id="p1_t0003", text="(", bbox_norm=(0.10, 0.20, 0.11, 0.23)),
        PageToken(token_id="p1_t0004", text="in", bbox_norm=(0.115, 0.20, 0.14, 0.23)),
        PageToken(token_id="p1_t0005", text="millions", bbox_norm=(0.145, 0.20, 0.24, 0.23)),
        PageToken(token_id="p1_t0006", text=")", bbox_norm=(0.245, 0.20, 0.255, 0.23)),
        PageToken(token_id="p1_t0007", text="January", bbox_norm=(0.10, 0.30, 0.18, 0.33)),
        PageToken(token_id="p1_t0008", text="15", bbox_norm=(0.19, 0.30, 0.22, 0.33)),
        PageToken(token_id="p1_t0009", text=",", bbox_norm=(0.222, 0.30, 0.23, 0.33)),
        PageToken(token_id="p1_t0010", text="2026", bbox_norm=(0.235, 0.30, 0.29, 0.33)),
        PageToken(token_id="p1_t0011", text="Acme", bbox_norm=(0.10, 0.40, 0.16, 0.43)),
        PageToken(token_id="p1_t0012", text="Corp", bbox_norm=(0.17, 0.40, 0.23, 0.43)),
        PageToken(token_id="p1_t0013", text=",", bbox_norm=(0.232, 0.40, 0.24, 0.43)),
        PageToken(token_id="p1_t0014", text="Inc.", bbox_norm=(0.245, 0.40, 0.29, 0.43)),
        PageToken(token_id="p1_t0015", text="1.234,56", bbox_norm=(0.10, 0.50, 0.22, 0.53)),
        PageToken(token_id="p1_t0016", text="05/06/2026", bbox_norm=(0.10, 0.60, 0.22, 0.63)),
    ]
    doc = _make_doc(tokens, ocr_used=False)

    candidates = [
        FieldCandidate(
            field_path="mixed_currency",
            value=1234.50,
            value_type="currency",
            currency="USD",
            scale_factor=1_000_000,
            scale_citation=TokenCitation(
                page_num=1,
                token_ids=["p1_t0003", "p1_t0004", "p1_t0005", "p1_t0006"],
                source_quote="(in millions)",
            ),
            citation=TokenCitation(
                page_num=1,
                token_ids=["p1_t0000", "p1_t0001", "p1_t0002"],
                source_quote="$1,234.50 USD",
            ),
        ),
        FieldCandidate(
            field_path="mixed_date",
            value="2026-01-15",
            value_type="date",
            citation=TokenCitation(
                page_num=1,
                token_ids=["p1_t0007", "p1_t0008", "p1_t0009", "p1_t0010"],
                source_quote="January 15, 2026",
            ),
        ),
        FieldCandidate(
            field_path="mixed_entity",
            value="Acme Corp, Inc.",
            value_type="string",
            citation=TokenCitation(
                page_num=1,
                token_ids=["p1_t0011", "p1_t0012", "p1_t0013", "p1_t0014"],
                source_quote="Acme Corp, Inc.",
            ),
        ),
    ]
    rep = verify_extraction(doc, candidates)
    assert rep.rejected == []
    assert [v.match_method for v in rep.verified] == ["normalized", "normalized", "normalized"]
    assert rep.verified[0].value_normalized == NormalizedNumeric(
        amount_minor_units=123_450_000_000,
        currency="USD",
        scale_factor=1_000_000,
        raw_numeric="1234.5",
    )
    assert rep.verified[1].value_normalized == "2026-01-15"
    assert rep.verified[2].value_normalized == "Acme Corp, Inc."

    for bare_locale in ("de", "es", "it", "nl", "pt", "fr"):
        eu_rep = verify_extraction(
            doc,
            [
                FieldCandidate(
                    field_path="eu_num",
                    value=Decimal("1234.56"),
                    value_type="number",
                    citation=TokenCitation(
                        page_num=1, token_ids=["p1_t0015"], source_quote="1.234,56"
                    ),
                ),
                FieldCandidate(
                    field_path="eu_date",
                    value="2026-06-05",
                    value_type="date",
                    citation=TokenCitation(
                        page_num=1, token_ids=["p1_t0016"], source_quote="05/06/2026"
                    ),
                ),
            ],
            locale_hint=bare_locale,
        )
        assert eu_rep.rejected == []
        assert len(eu_rep.verified) == 2


def test_verify_general_three_letter_iso_currency_codes() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="SEK", bbox_norm=(0.10, 0.10, 0.16, 0.13)),
        PageToken(token_id="p1_t0001", text="1,200.00", bbox_norm=(0.17, 0.10, 0.27, 0.13)),
        PageToken(token_id="p1_t0002", text="500.00PLN", bbox_norm=(0.10, 0.20, 0.22, 0.23)),
        PageToken(token_id="p1_t0003", text="ZAR 75.50", bbox_norm=(0.10, 0.30, 0.22, 0.33)),
    ]
    doc = _make_doc(tokens)

    ok_cands = [
        FieldCandidate(
            field_path="sek_amt",
            value=1200.0,
            value_type="currency",
            currency="SEK",
            citation=TokenCitation(
                page_num=1, token_ids=["p1_t0000", "p1_t0001"], source_quote="SEK 1,200.00"
            ),
        ),
        FieldCandidate(
            field_path="pln_amt",
            value="500.00",
            value_type="currency",
            currency="PLN",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0002"], source_quote="500.00PLN"),
        ),
        FieldCandidate(
            field_path="zar_amt",
            value=Decimal("75.50"),
            value_type="currency",
            currency="ZAR",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0003"], source_quote="ZAR 75.50"),
        ),
    ]
    rep_ok = verify_extraction(doc, ok_cands)
    assert rep_ok.rejected == []
    assert [v.value_normalized for v in rep_ok.verified] == [
        NormalizedNumeric(
            amount_minor_units=120000, currency="SEK", scale_factor=1, raw_numeric="1200.0"
        ),
        NormalizedNumeric(
            amount_minor_units=50000, currency="PLN", scale_factor=1, raw_numeric="500.00"
        ),
        NormalizedNumeric(
            amount_minor_units=7550, currency="ZAR", scale_factor=1, raw_numeric="75.50"
        ),
    ]

    conflict_cand = FieldCandidate(
        field_path="sek_as_usd",
        value=1200.0,
        value_type="currency",
        currency="USD",
        citation=TokenCitation(
            page_num=1, token_ids=["p1_t0000", "p1_t0001"], source_quote="SEK 1,200.00"
        ),
    )
    rep_conflict = verify_extraction(doc, [conflict_cand])
    assert rep_conflict.verified == []
    assert rep_conflict.rejected[0].reason_code == ReasonCode.VALUE_MISMATCH


def test_verify_glued_iso_conflicts_english_words_and_number_currency_check() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="500.00PLN", bbox_norm=(0.10, 0.10, 0.22, 0.13)),
        PageToken(token_id="p1_t0001", text="SEK1,200.00", bbox_norm=(0.10, 0.20, 0.24, 0.23)),
        PageToken(token_id="p1_t0002", text="€500.00", bbox_norm=(0.10, 0.40, 0.20, 0.43)),
        PageToken(token_id="p1_t0003", text="TOTAL", bbox_norm=(0.087, 0.30, 0.092, 0.33)),
        PageToken(token_id="p1_t0004", text="FOR", bbox_norm=(0.093, 0.30, 0.096, 0.33)),
        PageToken(token_id="p1_t0005", text="QTD", bbox_norm=(0.097, 0.30, 0.100, 0.33)),
        PageToken(token_id="p1_t0006", text="$1,200.00", bbox_norm=(0.102, 0.30, 0.200, 0.33)),
    ]
    doc = _make_doc(tokens)

    glued_pln_as_usd = FieldCandidate(
        field_path="glued_pln",
        value=500.0,
        value_type="currency",
        currency="USD",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote="500.00PLN"),
    )
    glued_sek_as_usd = FieldCandidate(
        field_path="glued_sek",
        value=1200.0,
        value_type="currency",
        currency="USD",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0001"], source_quote="SEK1,200.00"),
    )
    number_type_with_curr_conflict = FieldCandidate(
        field_path="num_curr_conflict",
        value=500.0,
        value_type="number",
        currency="USD",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0002"], source_quote="€500.00"),
    )
    english_words_ok = FieldCandidate(
        field_path="phrase_ok",
        value=1200.0,
        value_type="currency",
        currency="USD",
        citation=TokenCitation(
            page_num=1,
            token_ids=["p1_t0006"],
            source_quote="TOTAL FOR QTD $1,200.00",
        ),
    )

    rep = verify_extraction(
        doc,
        [glued_pln_as_usd, glued_sek_as_usd, number_type_with_curr_conflict, english_words_ok],
    )
    assert [v.field_path for v in rep.verified] == ["phrase_ok"]
    assert [r.reason_code for r in rep.rejected] == [
        ReasonCode.VALUE_MISMATCH,
        ReasonCode.VALUE_MISMATCH,
        ReasonCode.VALUE_MISMATCH,
    ]


def test_verify_non_currency_labels_parenthesized_code_and_schema_currency_guards() -> None:
    tokens = [
        PageToken(token_id="p1_t0000", text="JAN-2026", bbox_norm=(0.088, 0.10, 0.100, 0.13)),
        PageToken(token_id="p1_t0001", text="$1,200.00", bbox_norm=(0.102, 0.10, 0.200, 0.13)),
        PageToken(token_id="p1_t0002", text="DOC100", bbox_norm=(0.10, 0.20, 0.18, 0.23)),
        PageToken(token_id="p1_t0003", text="INV-100", bbox_norm=(0.10, 0.30, 0.18, 0.33)),
        PageToken(token_id="p1_t0004", text="($1,234.50)", bbox_norm=(0.10, 0.40, 0.22, 0.43)),
        PageToken(token_id="p1_t0005", text="USD", bbox_norm=(0.225, 0.40, 0.27, 0.43)),
        PageToken(token_id="p1_t0006", text="2026-03-15", bbox_norm=(0.10, 0.50, 0.20, 0.53)),
    ]
    doc = _make_doc(tokens)

    cands = [
        FieldCandidate(
            field_path="jan_label_ok",
            value=1200.0,
            value_type="currency",
            currency="USD",
            citation=TokenCitation(
                page_num=1,
                token_ids=["p1_t0001"],
                source_quote="JAN-2026 $1,200.00",
            ),
        ),
        FieldCandidate(
            field_path="parens_plus_code",
            value="-1234.50",
            value_type="currency",
            currency="USD",
            citation=TokenCitation(
                page_num=1,
                token_ids=["p1_t0004", "p1_t0005"],
                source_quote="($1,234.50) USD",
            ),
        ),
        FieldCandidate(
            field_path="doc100_not_num",
            value=100,
            value_type="number",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0002"], source_quote="DOC100"),
        ),
        FieldCandidate(
            field_path="inv100_not_num",
            value=-100,
            value_type="number",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0003"], source_quote="INV-100"),
        ),
        FieldCandidate(
            field_path="non_ascii_currency",
            value=100,
            value_type="currency",
            currency="ÜSD",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0001"], source_quote="$1,200.00"),
        ),
        FieldCandidate(
            field_path="currency_on_date",
            value="2026-03-15",
            value_type="date",
            currency="USD",
            citation=TokenCitation(page_num=1, token_ids=["p1_t0006"], source_quote="2026-03-15"),
        ),
    ]
    rep = verify_extraction(doc, cands)
    assert [v.field_path for v in rep.verified] == ["jan_label_ok", "parens_plus_code"]
    assert rep.verified[1].value_normalized == NormalizedNumeric(
        amount_minor_units=-123450, currency="USD", scale_factor=1, raw_numeric="-1234.50"
    )
    rej = {r.field_path: r.reason_code for r in rep.rejected}
    assert rej == {
        "doc100_not_num": ReasonCode.VALUE_MISMATCH,
        "inv100_not_num": ReasonCode.VALUE_MISMATCH,
        "non_ascii_currency": ReasonCode.SCHEMA_INVALID,
        "currency_on_date": ReasonCode.SCHEMA_INVALID,
    }
