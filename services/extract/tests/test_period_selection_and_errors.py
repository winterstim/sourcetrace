"""Whole-document extraction: rejections survive a later failure, conflicts never go to a model."""

import hashlib
import re
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import SecretStr

from core_verify import (
    FieldCandidate,
    ParsedDocument,
    ReasonCode,
    TokenCitation,
    document_period,
    parse_document,
    verify_extraction_with_scale_guard,
)
from extract.config import ExtractSettings
from extract.doc_types import DOC_TYPE_REGISTRY, DocTypeSpec, FieldSpec, register_doc_type
from extract.engine import _select_by_period, extract_document
from extract.models import (
    CitationOutput,
    DocumentInput,
    ExtractedFieldOutput,
    ExtractionOutput,
)
from llm_adapter import LLMRequest, LLMResponse, ProviderTimeoutError, TokenUsage


def _response(fields: list[ExtractedFieldOutput]) -> LLMResponse[ExtractionOutput]:
    parsed = ExtractionOutput(fields=fields)
    return LLMResponse(
        parsed=parsed,
        raw_text=parsed.model_dump_json(),
        provider="openai",
        model="test",
        usage=TokenUsage(
            input_tokens=1,
            output_tokens=1,
            total_tokens=2,
            estimated_cost_usd=Decimal("0"),
            pricing_version="test",
        ),
        latency_ms=1,
        attempts=1,
        prompt_sha256="a" * 64,
    )


def test_a_rejection_from_an_early_part_survives_a_later_part_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = DocTypeSpec(
        name="early_rejection_test",
        schema_version="1",
        description="test",
        system_prompt="Extract the target.",
        fields=(FieldSpec(field_path="target", value_type="string", description="Target"),),
    )
    register_doc_type(spec)
    html = ("<html><body>" + " filler" * 500 + "</body></html>").encode()
    path = tmp_path / "document.html"
    path.write_bytes(html)
    settings = ExtractSettings(
        env="ci",
        database_url=SecretStr("postgres://unused"),
        data_dir=tmp_path / "data",
        extract_max_page_chars=500,
    )
    calls = 0

    def fake_call(
        request: LLMRequest[ExtractionOutput], **kwargs: object
    ) -> LLMResponse[ExtractionOutput]:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise ProviderTimeoutError("timed out")
        match = re.search(r"\[(p1_t\d+)\]filler", request.messages[1].content)
        assert match is not None
        # Part 1 proposes a value the cited token does not show; part 2 cites a true one.
        value = "WRONG" if calls == 1 else "filler"
        return _response(
            [
                ExtractedFieldOutput(
                    field_path="target",
                    value=value,
                    citation=CitationOutput(
                        page_num=1, token_ids=[match.group(1)], source_quote="filler"
                    ),
                )
            ]
        )

    monkeypatch.setattr("extract.engine.call_structured", fake_call)
    try:
        doc = DocumentInput(
            doc_id=hashlib.sha256(html).hexdigest(),
            doc_type=spec.name,
            mime_type="text/html",
            file_path=path,
        )
        outcome = extract_document(doc, run_id=uuid4(), settings=settings)
    finally:
        DOC_TYPE_REGISTRY.pop(spec.name, None)
    assert calls == 3
    assert not outcome.verified_fields
    assert any(r.reason_code == ReasonCode.VALUE_MISMATCH for r in outcome.rejected_fields)


_COVER = "FORM 10-Q For the quarterly period ended September 30, 2026"
_ROWS = (
    "<table><tr><th></th><th>Three Months Ended September 30, 2026</th></tr>"
    "<tr><td>Revenues</td><td>127,577</td></tr></table>"
    "<table><tr><th></th><th>2026</th></tr><tr><td>Revenues</td><td>130,000</td></tr></table>"
    "<table><tr><th></th><th>Three Months Ended September 30, 2026</th></tr>"
    "<tr><td>Revenues</td><td>128,000</td></tr></table>"
)


def _verified(tmp_path: Path, value: str, nth: int = 0):  # type: ignore[no-untyped-def]
    path = tmp_path / "doc.html"
    path.write_text(f"<html><body><p>{_COVER}</p>{_ROWS}</body></html>", encoding="utf-8")
    doc = parse_document(path, "ab" * 32, cache_dir=tmp_path / "cache")
    page = doc.pages[0]
    texts = [t.text for t in page.tokens]
    idx = [i for i, text in enumerate(texts) if text == value][nth]
    candidate = FieldCandidate(
        field_path="amount",
        value=value.replace(",", ""),
        value_type="number",
        citation=TokenCitation(
            page_num=1, token_ids=[page.tokens[idx].token_id], source_quote=value
        ),
    )
    report = verify_extraction_with_scale_guard(doc, [candidate], period_field_paths={"amount"})
    assert report.verified, report.rejected
    return doc, report.verified[0]


def test_conflicting_verified_values_are_ranked_by_cited_period_not_by_a_model(
    tmp_path: Path,
) -> None:
    doc, full_date = _verified(tmp_path, "127,577")
    _doc, year_only = _verified(tmp_path, "130,000")
    pages = {page.page_num: page for page in doc.pages}
    period = document_period(doc)
    # A full period end outranks a bare year header.
    assert _select_by_period([year_only, full_date], pages, period) == full_date
    # Two equally firm, different values are left for review.
    _doc2, other = _verified(tmp_path, "128,000")
    assert _select_by_period([full_date, other], pages, period) is None
    # Without a known report period nothing is chosen.
    assert _select_by_period([year_only, full_date], pages, document_period(_empty(doc))) is None


def _empty(doc: ParsedDocument) -> ParsedDocument:
    page = doc.pages[0].model_copy(update={"text": "nothing", "tokens": doc.pages[0].tokens})
    return doc.model_copy(update={"pages": [page]})
