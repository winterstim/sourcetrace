import tempfile
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from core_verify import (
    FieldCandidate,
    NormalizedNumeric,
    PageToken,
    ParsedDocument,
    ParsedPage,
    TokenCitation,
    compute_tokens_sha256,
    parse_document,
    union_bbox,
    verify_extraction,
)
from core_verify.tokens import clamp_bbox

_any_finite_float = st.floats(
    min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
)
_valid_bbox = (
    st.tuples(
        st.floats(min_value=0.0, max_value=0.98, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.0, max_value=0.98, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.001, max_value=0.02, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.001, max_value=0.02, allow_nan=False, allow_infinity=False),
    )
    .map(lambda t: (round(t[0], 6), round(t[1], 6), round(t[0] + t[2], 6), round(t[1] + t[3], 6)))
    .filter(lambda b: 0.0 <= b[0] < b[2] <= 1.0 and 0.0 <= b[1] < b[3] <= 1.0)
)
_word_st = st.text(
    alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd")),
    min_size=1,
    max_size=12,
)


def _single_token_doc(
    token_text: str, extra_tokens: list[PageToken] | None = None
) -> ParsedDocument:
    tokens = [PageToken(token_id="p1_t0000", text=token_text, bbox_norm=(0.1, 0.1, 0.3, 0.15))]
    if extra_tokens:
        tokens.extend(extra_tokens)
    page = ParsedPage(
        page_num=1,
        width_pt=612.0,
        height_pt=792.0,
        rotation_applied=0,
        ocr_used=False,
        ocr_confidence=None,
        text=" ".join(t.text for t in tokens),
        tokens=tokens,
        tables=[],
        tokens_sha256=compute_tokens_sha256(tokens),
        image_path=None,
    )
    return ParsedDocument(
        doc_id="0" * 64,
        mime_type="application/pdf",
        page_count=1,
        pages=[page],
    )


def _format_eu_number(amount: Decimal) -> str:
    sign_neg = amount < 0
    abs_val = abs(amount)
    int_part, frac_part = f"{abs_val:.2f}".split(".")
    grouped = f"{int(int_part):,}".replace(",", ".")
    formatted = f"{grouped},{frac_part}"
    return f"({formatted})" if sign_neg else formatted


@given(x0=_any_finite_float, y0=_any_finite_float, x1=_any_finite_float, y1=_any_finite_float)
@settings(max_examples=120)
def test_property_clamp_bbox_bounds(x0: float, y0: float, x1: float, y1: float) -> None:
    box = clamp_bbox(x0, y0, x1, y1)
    if box is not None:
        bx0, by0, bx1, by1 = box
        assert 0.0 <= bx0 < bx1 <= 1.0
        assert 0.0 <= by0 < by1 <= 1.0


def test_clamp_bbox_rejects_half_to_even_zero_span() -> None:
    assert clamp_bbox(0.50000151, 0.1, 0.50000249, 0.2) is None
    edge = clamp_bbox(0.5000015, 0.1, 0.5000025, 0.2)
    assert edge is None or (0.0 <= edge[0] < edge[2] <= 1.0 and 0.0 <= edge[1] < edge[3] <= 1.0)


@given(boxes=st.lists(_valid_bbox, min_size=1, max_size=10))
@settings(max_examples=100)
def test_property_union_bbox_encloses_inputs(
    boxes: list[tuple[float, float, float, float]],
) -> None:
    u = union_bbox(boxes)
    assert u == union_bbox(list(reversed(boxes)))
    assert 0.0 <= u[0] < u[2] <= 1.0
    assert 0.0 <= u[1] < u[3] <= 1.0
    for bx0, by0, bx1, by1 in boxes:
        assert u[0] <= bx0
        assert u[1] <= by0
        assert u[2] >= bx1
        assert u[3] >= by1


@given(lines=st.lists(st.lists(_word_st, min_size=1, max_size=8), min_size=1, max_size=12))
@settings(max_examples=30)
def test_property_parsed_html_tokens_obey_bbox_bounds(lines: list[list[str]]) -> None:
    paragraphs = "".join(f"<p>{' '.join(line)}</p>" for line in lines)
    html_body = f"<!DOCTYPE html><html><body>{paragraphs}</body></html>"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        html_path = tmp_dir / "prop.html"
        html_path.write_text(html_body, encoding="utf-8")
        parsed = parse_document(html_path, "a" * 64, cache_dir=tmp_dir / "cache")

    tokens = parsed.pages[0].tokens
    assert len(tokens) == sum(len(line) for line in lines)
    for tok in tokens:
        x0, y0, x1, y1 = tok.bbox_norm
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0


@given(cents=st.integers(min_value=-999_999_999, max_value=999_999_999))
@settings(max_examples=100)
def test_property_currency_accounting_roundtrip(cents: int) -> None:
    amount = Decimal(cents) / Decimal(100)
    abs_str = f"{abs(amount):,.2f}"
    token_str = f"(${abs_str})" if cents < 0 else f"${abs_str}"

    doc = _single_token_doc(token_str)
    cand = FieldCandidate(
        field_path="amount",
        value=amount,
        value_type="currency",
        currency="USD",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote=token_str),
    )

    report = verify_extraction(doc, [cand])
    assert len(report.verified) == 1
    assert report.rejected == []
    norm = report.verified[0].value_normalized
    assert isinstance(norm, NormalizedNumeric)
    assert norm.amount_minor_units == cents


@given(cents=st.integers(min_value=-999_999_999, max_value=999_999_999))
@settings(max_examples=100)
def test_property_eu_number_formatting_roundtrip(cents: int) -> None:
    amount = Decimal(cents) / Decimal(100)
    token_str = _format_eu_number(amount)

    doc = _single_token_doc(token_str)
    cand = FieldCandidate(
        field_path="eu_amount",
        value=amount,
        value_type="number",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote=token_str),
    )

    report = verify_extraction(doc, [cand], locale_hint="de_DE")
    assert len(report.verified) == 1
    assert report.rejected == []
    norm = report.verified[0].value_normalized
    assert isinstance(norm, NormalizedNumeric)
    assert norm.amount_minor_units == cents


@given(
    cents=st.integers(min_value=-100_000, max_value=100_000),
    scale=st.sampled_from([1, 1_000, 1_000_000, 1_000_000_000]),
)
@settings(max_examples=80)
def test_property_scaled_number_roundtrip(cents: int, scale: int) -> None:
    scale_word = {1: "unit", 1_000: "thousands", 1_000_000: "millions", 1_000_000_000: "billions"}[
        scale
    ]
    amount = Decimal(cents) / Decimal(100)
    token_str = f"{amount:.2f}"
    scale_tok = PageToken(token_id="p1_t0001", text=scale_word, bbox_norm=(0.4, 0.1, 0.6, 0.15))
    doc = _single_token_doc(token_str, extra_tokens=[scale_tok])

    scale_cit = (
        None
        if scale == 1
        else TokenCitation(page_num=1, token_ids=["p1_t0001"], source_quote=scale_word)
    )
    cand = FieldCandidate(
        field_path="scaled_amount",
        value=amount,
        value_type="number",
        scale_factor=scale,
        scale_citation=scale_cit,
        citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote=token_str),
    )
    report = verify_extraction(doc, [cand])
    assert len(report.verified) == 1
    norm = report.verified[0].value_normalized
    assert isinstance(norm, NormalizedNumeric)
    assert norm.amount_minor_units == cents * scale
    assert norm.scale_factor == scale


@given(
    dt=st.dates(min_value=date(1990, 1, 1), max_value=date(2035, 12, 31)),
    mode=st.sampled_from(["iso", "en_US", "en_GB"]),
)
@settings(max_examples=90)
def test_property_date_locale_roundtrip(dt: date, mode: str) -> None:
    if mode == "iso":
        token_str = dt.isoformat()
        locale_hint = None
    elif mode == "en_US":
        token_str = f"{dt.month:02d}/{dt.day:02d}/{dt.year:04d}"
        locale_hint = "en_US"
    else:
        token_str = f"{dt.day:02d}/{dt.month:02d}/{dt.year:04d}"
        locale_hint = "en_GB"

    doc = _single_token_doc(token_str)
    cand = FieldCandidate(
        field_path="record_date",
        value=dt.isoformat(),
        value_type="date",
        citation=TokenCitation(page_num=1, token_ids=["p1_t0000"], source_quote=token_str),
    )
    report = verify_extraction(doc, [cand], locale_hint=locale_hint)
    assert len(report.verified) == 1
    assert report.verified[0].value_normalized == dt.isoformat()


@given(text=st.text(min_size=1, max_size=30))
@settings(max_examples=50)
def test_property_tokens_sha256_deterministic(text: str) -> None:
    tok = PageToken(token_id="p1_t0000", text=text, bbox_norm=(0.1, 0.1, 0.2, 0.2))
    digest_a = compute_tokens_sha256([tok])
    digest_b = compute_tokens_sha256([tok])
    assert digest_a == digest_b
    assert len(digest_a) == 64
    assert digest_a == digest_a.lower()


@given(
    items=st.lists(
        st.tuples(_word_st, st.booleans(), st.booleans()),
        min_size=1,
        max_size=15,
    )
)
@settings(max_examples=50)
def test_property_verify_extraction_conserves_candidates(
    items: list[tuple[str, bool, bool]],
) -> None:
    doc = _single_token_doc("Alpha")
    candidates: list[FieldCandidate] = []
    for idx, (label, has_cit, is_refused) in enumerate(items):
        field_path = f"field_{idx}_{label}"
        if is_refused:
            candidates.append(
                FieldCandidate(
                    field_path=field_path,
                    value=None,
                    value_type="string",
                    status="refused",
                    refusal_reason="Unavailable",
                )
            )
        elif has_cit:
            candidates.append(
                FieldCandidate(
                    field_path=field_path,
                    value="Alpha",
                    value_type="string",
                    citation=TokenCitation(
                        page_num=1, token_ids=["p1_t0000"], source_quote="Alpha"
                    ),
                )
            )
        else:
            candidates.append(
                FieldCandidate(
                    field_path=field_path,
                    value="Alpha",
                    value_type="string",
                    citation=None,
                )
            )

    report = verify_extraction(doc, candidates)
    assert len(report.verified) + len(report.rejected) == len(candidates)
    in_paths = Counter(c.field_path for c in candidates)
    out_paths = Counter(
        [v.field_path for v in report.verified] + [r.field_path for r in report.rejected]
    )
    assert in_paths == out_paths
