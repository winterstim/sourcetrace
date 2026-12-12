"""Chunk merging routes disagreeing values to review instead of picking one."""

from decimal import Decimal

from core_verify import (
    NormalizedNumeric,
    PageToken,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    RejectedField,
    VerifiedField,
)
from extract.chunking import ChunkResult, merge_chunk_results
from extract.doc_types import get_doc_type
from extract.page_select import rank_pages


def _money(path: str, page: int, raw: str, minor: int, scale: int = 1) -> VerifiedField:
    return VerifiedField(
        field_path=path,
        value_raw=raw,
        value_normalized=NormalizedNumeric(
            amount_minor_units=minor, currency="USD", scale_factor=scale, raw_numeric=raw
        ),
        value_type="currency",
        currency="USD",
        scale_factor=scale,
        page_num=page,
        token_ids=[f"p{page}_t0001"],
        bbox_norm=(0.1, 0.1, 0.2, 0.2),
        source_quote=raw,
        match_method="exact",
        match_score=1.0,
    )


def _proposal(
    path: str, value: str, reason: ReasonCode = ReasonCode.SCALE_UNVERIFIED
) -> RejectedField:
    return RejectedField(
        field_path=path, proposed_value=value, reason_code=reason, reason_detail="rejected"
    )


def test_two_parts_verifying_different_values_go_to_review() -> None:
    results = [
        ChunkResult(1, (_money("rev", 3, "482.5", 48_250), _money("cash", 3, "77", 7_700)), ()),
        ChunkResult(1, (_money("rev", 4, "411.2", 41_120),), ()),
    ]
    verified, rejected = merge_chunk_results(results)
    assert [v.field_path for v in verified] == ["cash"]
    assert [r.field_path for r in rejected] == ["rev"]
    assert "Conflicting verified values" in rejected[0].reason_detail
    assert merge_chunk_results(list(reversed(results))) == (verified, rejected)


def test_agreeing_values_across_chunks_still_verify_from_the_earliest() -> None:
    results = [
        ChunkResult(2, (_money("rev", 9, "482.5", 48_250),), ()),
        ChunkResult(1, (_money("rev", 3, "482.5", 48_250),), ()),
    ]
    verified, rejected = merge_chunk_results(results)
    assert [v.page_num for v in verified] == [3] and not rejected


def test_earlier_rejected_different_value_does_not_block_a_verified_one() -> None:
    results = [
        ChunkResult(1, (), (_proposal("rev", "411.2"),)),
        ChunkResult(2, (_money("rev", 9, "482.5", 48_250),), ()),
    ]
    verified, rejected = merge_chunk_results(results)
    assert [v.value_raw for v in verified] == ["482.5"] and not rejected


def test_two_verified_values_still_conflict_despite_a_rejected_proposal() -> None:
    results = [
        ChunkResult(1, (), (_proposal("rev", "411.2"),)),
        ChunkResult(2, (_money("rev", 9, "482.5", 48_250),), ()),
        ChunkResult(3, (_money("rev", 11, "500.0", 50_000),), ()),
    ]
    verified, rejected = merge_chunk_results(results)
    assert not verified and rejected[0].reason_code == ReasonCode.SCHEMA_INVALID
    assert "Conflicting verified values" in rejected[0].reason_detail


def test_earlier_rejection_of_the_same_value_is_not_a_conflict() -> None:
    results = [
        ChunkResult(1, (), (_proposal("rev", "482.5"), _proposal("cash", "77,000,000"))),
        ChunkResult(
            2,
            (_money("rev", 9, "$482.5", 48_250), _money("cash", 9, "77", 7_700, scale=1_000_000)),
            (),
        ),
        ChunkResult(3, (), (_proposal("rev", Decimal("1")),)),
    ]
    verified, rejected = merge_chunk_results(results)
    assert {v.field_path for v in verified} == {"rev", "cash"} and not rejected


def test_refusals_never_conflict() -> None:
    results = [
        ChunkResult(1, (), (_proposal("rev", "n/a", ReasonCode.LLM_REFUSED),)),
        ChunkResult(2, (_money("rev", 9, "482.5", 48_250),), ()),
    ]
    verified, rejected = merge_chunk_results(results)
    assert len(verified) == 1 and not rejected


def _page(number: int, words: str) -> ParsedPage:
    tokens = [
        PageToken(token_id=f"p{number}_t{i:04}", text=w, bbox_norm=(0.1, 0.1, 0.2, 0.2))
        for i, w in enumerate(words.split())
    ]
    return ParsedPage(
        page_num=number,
        width_pt=100,
        height_pt=100,
        rotation_applied=0,
        ocr_used=False,
        text=words,
        tokens=tokens,
        tables=[],
        tokens_sha256="a" * 64,
    )


def test_statement_title_pages_outrank_pages_that_only_mention_them() -> None:
    mention = "See the Consolidated Statements of Operations revenue operating income"
    title = "CONSOLIDATED STATEMENTS OF OPERATIONS revenue operating income"
    doc = ParsedDocument(
        doc_id="a" * 64,
        mime_type="text/html",
        page_count=3,
        pages=[_page(1, "cover"), _page(2, mention), _page(3, title)],
    )
    ranked = rank_pages(doc, get_doc_type("sec_filing"))
    scores = {item.page_num: item.score for item in ranked}
    assert scores[3] > scores[2]


def test_sec_filing_amounts_are_checked_against_the_latest_period() -> None:
    from extract.engine import _period_paths

    assert _period_paths(get_doc_type("sec_filing")) == {
        "total_revenue",
        "operating_income",
        "cash_equivalents",
    }
    assert _period_paths(get_doc_type("synthetic_invoice")) == frozenset()
