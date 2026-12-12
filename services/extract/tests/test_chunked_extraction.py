import json
import re
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import respx
from pydantic import SecretStr

from core_verify import ParsedDocument, ParsedPage, ReasonCode, RejectedField, VerifiedField
from core_verify.models import PageToken
from extract import engine
from extract.chunking import ChunkResult, merge_chunk_results, plan_chunks
from extract.config import ExtractSettings
from extract.doc_types import get_doc_type
from extract.errors import ExtractionBudgetError
from extract.models import (
    CitationOutput,
    DocumentInput,
    ExtractedFieldOutput,
    ExtractionOutput,
)
from extract.page_select import select_pages
from llm_adapter import (
    LLMRequest,
    LLMResponse,
    ProviderRefusalError,
    RateLimitError,
    SchemaValidationError,
    TokenUsage,
    call_structured,
)

_DOC_ID = "ab" * 32
_RUN_ID = UUID("11111111-2222-3333-4444-555555555555")
_TOKEN_RE = re.compile(r"\[(p(\d+)_t\d{4})\](\S+)")
_FIELD_LINE_RE = re.compile(r"^- `([a-z_]+)` \[", re.MULTILINE)


def _words(text: str) -> list[str]:
    return text.split()


_FILLER = _words(
    "The company faces competition risk factors including supply chain disruption cyber "
    "incidents regulatory change litigation hiring and general economic conditions across "
    "its markets and customers"
)
_COVER = _words(
    "UNITED STATES SECURITIES AND EXCHANGE COMMISSION FORM 10-K ANNUAL REPORT Commission "
    "file number 001-99999 Central Index Key 0000900001 Meridian Orbital Technologies Inc. "
    "exact name of registrant as specified in its charter For the fiscal year ended "
    "December 31, 2025 Date of report 2026-02-24"
)
_INCOME = _words(
    "CONSOLIDATED STATEMENTS OF OPERATIONS (in dollars) For the year ended December 31, "
    "2025 Total revenues $482,500,000.00 "
    "$411,200,000.00 Cost of revenues $300,100,000.00 $270,000,000.00 Operating income "
    "$74,125,000.00 $60,000,000.00 Net income $50,000,000.00 $41,000,000.00"
)
_BALANCE = _words(
    "CONSOLIDATED BALANCE SHEETS (in dollars) As of December 31, 2025 Cash and cash "
    "equivalents $34,900,000.00 "
    "$30,000,000.00 Accounts receivable $90,000,000.00 $85,000,000.00 Total assets "
    "$900,000,000.00 $850,000,000.00"
)


def _page(page_num: int, words: list[str]) -> ParsedPage:
    tokens = [
        PageToken(
            token_id=f"p{page_num}_t{index:04d}",
            text=word,
            bbox_norm=(
                0.05 + (index % 10) * 0.09,
                0.02 + (index // 10) * 0.02,
                0.05 + (index % 10) * 0.09 + 0.08,
                0.02 + (index // 10) * 0.02 + 0.015,
            ),
        )
        for index, word in enumerate(words)
    ]
    return ParsedPage(
        page_num=page_num,
        width_pt=612.0,
        height_pt=792.0,
        rotation_applied=0,
        ocr_used=False,
        text=" ".join(words),
        tokens=tokens,
        tables=[],
        tokens_sha256="0" * 64,
    )


def _long_filing(page_count: int = 40, *, statements: tuple[int, int] = (22, 31)) -> ParsedDocument:
    pages: list[ParsedPage] = []
    for num in range(1, page_count + 1):
        if num == 1:
            words = _COVER
        elif num == statements[0]:
            words = _INCOME
        elif num == statements[1]:
            words = _BALANCE
        else:
            words = (_FILLER * 12)[: 150 + num]
        pages.append(_page(num, list(words)))
    return ParsedDocument(doc_id=_DOC_ID, mime_type="text/html", page_count=page_count, pages=pages)


def _settings(tmp_path: Path, **overrides: Any) -> ExtractSettings:
    values: dict[str, Any] = {
        "env": "ci",
        "database_url": SecretStr("postgresql://unused:unused@localhost:1/unused"),
        "data_dir": tmp_path / "data",
        "llm_api_key": SecretStr("sk-test-key"),
        "llm_base_url": "https://llm.example.test/v1",
        "llm_provider": "openai",
        "llm_model": "gpt-4o-mini",
        "extract_max_pages_selected": 6,
        "extract_chunk_max_pages": 1,
        "extract_chunk_max_chars": 20_000,
        "extract_optional_field_chunks": 10,
    }
    values.update(overrides)
    return ExtractSettings(**values)


def _doc() -> DocumentInput:
    return DocumentInput(
        doc_id=_DOC_ID,
        doc_type="sec_filing",
        mime_type="text/html",
        file_path=Path("unused.html"),
    )


def _citation(content: str, phrase: str) -> CitationOutput | None:
    words = phrase.split()
    tokens = [(int(p), t, w) for t, p, w in _TOKEN_RE.findall(content)]
    for i in range(len(tokens) - len(words) + 1):
        window = tokens[i : i + len(words)]
        if len({p for p, _, _ in window}) == 1 and [w for _, _, w in window] == words:
            return CitationOutput(
                page_num=window[0][0],
                token_ids=[t for _, t, _ in window],
                source_quote=phrase,
            )
    return None


_ANSWERS: dict[str, tuple[str, str]] = {
    "company_name": ("Meridian Orbital Technologies Inc.", "Meridian Orbital Technologies Inc."),
    "cik": ("0000900001", "0000900001"),
    "filing_date": ("2026-02-24", "2026-02-24"),
    "total_revenue": ("482500000.00", "$482,500,000.00"),
    "operating_income": ("74125000.00", "$74,125,000.00"),
    "cash_equivalents": ("34900000.00", "$34,900,000.00"),
}


def _usage() -> TokenUsage:
    return TokenUsage(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
        estimated_cost_usd=Decimal("0.000100"),
        pricing_version="2026-12",
    )


def _response(request: LLMRequest[Any], parsed: ExtractionOutput) -> LLMResponse[Any]:
    return LLMResponse(
        parsed=parsed,
        raw_text=parsed.model_dump_json(),
        provider=request.provider,
        model=request.model,
        usage=_usage(),
        latency_ms=1,
        attempts=1,
        prompt_sha256="b" * 64,
    )


def _requested(request: LLMRequest[Any]) -> list[str]:
    return _FIELD_LINE_RE.findall(request.messages[0].content)


def _honest_model(request: LLMRequest[Any], **_: object) -> LLMResponse[Any]:
    """Answer only requested fields that actually appear in the chunk, like a careful model."""
    content = request.messages[1].content
    out: list[ExtractedFieldOutput] = []
    for path in _requested(request):
        value, phrase = _ANSWERS[path]
        citation = _citation(content, phrase)
        if citation is None:
            out.append(
                ExtractedFieldOutput(
                    field_path=path, status="refused", refusal_reason="not in this part"
                )
            )
        else:
            out.append(
                ExtractedFieldOutput(
                    field_path=path,
                    value=value,
                    currency="USD"
                    if path in {"total_revenue", "operating_income", "cash_equivalents"}
                    else None,
                    citation=citation,
                )
            )
    return _response(request, ExtractionOutput(fields=out))


def _install(
    monkeypatch: pytest.MonkeyPatch,
    parsed: ParsedDocument,
    fake: Callable[..., LLMResponse[Any]],
) -> list[LLMRequest[Any]]:
    seen: list[LLMRequest[Any]] = []

    def _recording(request: LLMRequest[Any], **kwargs: object) -> LLMResponse[Any]:
        seen.append(request)
        return fake(request, **kwargs)

    monkeypatch.setattr(engine, "parse_verified_document", lambda *a, **k: parsed)
    monkeypatch.setattr(engine, "call_structured", _recording)
    return seen


def test_page_selection_picks_financial_statement_pages_in_long_filing() -> None:
    parsed = _long_filing()
    spec = get_doc_type("sec_filing")
    selected = select_pages(parsed, spec, max_pages=6)
    nums = [item.page_num for item in selected]
    # Only the cover and the two statement pages score; filler prose is left out.
    assert set(nums) == {1, 22, 31}
    assert select_pages(parsed, spec, max_pages=6) == selected
    assert 22 in {i.page_num for i in select_pages(parsed, spec, max_pages=2)}


def test_page_selection_keeps_every_page_of_a_short_document() -> None:
    parsed = _long_filing(page_count=5, statements=(2, 3))
    selected = select_pages(parsed, get_doc_type("sec_filing"), max_pages=12)
    assert sorted(item.page_num for item in selected) == [1, 2, 3, 4, 5]


def test_page_selection_pulls_in_the_page_before_a_continued_table() -> None:
    parsed = _long_filing()
    pages = list(parsed.pages)
    pages[30] = _page(31, ["CONTINUED", *_BALANCE])
    pages[29] = _page(30, list(_FILLER * 3))
    parsed = parsed.model_copy(update={"pages": pages})
    spec = get_doc_type("sec_filing")
    nums = {item.page_num for item in select_pages(parsed, spec, max_pages=4)}
    assert {30, 31} <= nums


def _verified(
    path: str, page: int, tokens: list[str], value: str = "1", *, normalized: str | None = None
) -> VerifiedField:
    return VerifiedField(
        field_path=path,
        value_raw=value,
        value_normalized=normalized if normalized is not None else value,
        value_type="string",
        page_num=page,
        token_ids=tokens,
        bbox_norm=(0.1, 0.1, 0.2, 0.2),
        source_quote=value,
        match_method="exact",
        match_score=1.0,
    )


def _rejected(
    path: str, reason: ReasonCode, detail: str, value: str | None = None
) -> RejectedField:
    return RejectedField(
        field_path=path, proposed_value=value, reason_code=reason, reason_detail=detail
    )


def test_merge_prefers_verified_and_is_independent_of_chunk_order() -> None:
    results = [
        ChunkResult(
            1,
            verified=(_verified("a", 5, ["p5_t0002"], "late", normalized="same"),),
            rejected=(_rejected("b", ReasonCode.SCHEMA_INVALID, "Missing required field 'b'"),),
        ),
        ChunkResult(
            2,
            verified=(
                _verified("a", 3, ["p3_t0001"], "early", normalized="same"),
                _verified("b", 3, ["p3_t0009"]),
            ),
            rejected=(_rejected("c", ReasonCode.TOKEN_MISMATCH, "no match", "42"),),
        ),
        ChunkResult(
            3,
            verified=(),
            rejected=(
                _rejected("c", ReasonCode.LLM_REFUSED, "refused"),
                _rejected("d", ReasonCode.SCHEMA_INVALID, "Missing required field 'd'"),
                _rejected("d", ReasonCode.LLM_REFUSED, "not here"),
            ),
        ),
    ]
    forward = merge_chunk_results(results)
    assert merge_chunk_results(list(reversed(results))) == forward
    verified, rejected = forward
    assert [(v.field_path, v.value_raw) for v in verified] == [("a", "late"), ("b", "1")]
    # Earliest chunk wins among verified candidates: chunk 1 beats chunk 2 for field "a".
    assert {r.field_path: r.reason_code for r in rejected} == {
        "c": ReasonCode.TOKEN_MISMATCH,
        "d": ReasonCode.LLM_REFUSED,
    }
    assert rejected[0].proposed_value == "42"


def test_merge_ties_break_by_page_then_token_ids_and_keep_scale_context() -> None:
    first = _verified("a", 4, ["p4_t0007"], "x", normalized="v").model_copy(
        update={"scale_factor": 1000}
    )
    second = _verified("a", 2, ["p2_t0001"], "y", normalized="v").model_copy(
        update={"scale_factor": 1}
    )
    third = _verified("a", 2, ["p2_t0000"], "z", normalized="v").model_copy(
        update={"scale_factor": 1_000_000}
    )
    verified, _ = merge_chunk_results([ChunkResult(1, (first, second, third), ())])
    assert [(v.value_raw, v.scale_factor) for v in verified] == [("z", 1_000_000)]


def test_plan_chunks_bounds_pages_and_orders_by_relevance() -> None:
    parsed = _long_filing()
    spec = get_doc_type("sec_filing")
    selected = select_pages(parsed, spec, max_pages=6)
    chunks = plan_chunks(parsed, selected, max_chars=20_000, max_pages=2)
    assert all(len(c.page_nums) <= 2 for c in chunks)
    assert sorted(p for c in chunks for p in c.page_nums) == sorted(i.page_num for i in selected)
    assert [c.score for c in chunks] == sorted((c.score for c in chunks), reverse=True)
    assert plan_chunks(parsed, selected, max_chars=20_000, max_pages=2) == chunks
    tiny = plan_chunks(parsed, selected, max_chars=1_001, max_pages=6)
    assert all(len(c.page_nums) == 1 for c in tiny)


def test_per_chunk_partial_results_combine_and_only_unresolved_fields_are_requested(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parsed = _long_filing()
    seen = _install(monkeypatch, parsed, _honest_model)
    outcome = engine.extract_document(_doc(), run_id=_RUN_ID, settings=_settings(tmp_path))

    assert len(seen) == 3
    asked = [set(_requested(r)) for r in seen]
    assert len(asked[0]) == 6
    assert asked[1] < asked[0]
    assert asked[2] < asked[1]
    # Pages outside the selection never reach the model.
    sent = "".join(r.messages[1].content for r in seen)
    assert "[p5_t" not in sent
    assert "[p22_t0000]" in sent

    assert outcome.status == "completed"
    assert {v.field_path for v in outcome.verified_fields} == set(_ANSWERS)
    assert outcome.review_items == []
    assert outcome.token_input == 300
    assert outcome.cost_usd == Decimal("0.000300")


def test_chunked_run_is_deterministic_with_stable_idempotency_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parsed = _long_filing()
    seen = _install(monkeypatch, parsed, _honest_model)
    settings = _settings(tmp_path)
    runs = [engine.extract_document(_doc(), run_id=_RUN_ID, settings=settings) for _ in range(2)]
    keys = [str(r.idempotency_key) for r in seen]
    assert len(keys) == 6
    assert keys[:3] == keys[3:]
    assert len(set(keys[:3])) == 3
    assert all(":chunk:" in key for key in keys)

    def _shape(outcome: Any) -> list[tuple[str, str, int, tuple[str, ...]]]:
        return [
            (v.field_path, str(v.value_normalized), v.page_num, tuple(v.token_ids))
            for v in outcome.verified_fields
        ]

    assert _shape(runs[0]) == _shape(runs[1])


def test_failed_chunk_does_not_stop_later_chunks_and_missing_fields_go_to_review(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parsed = _long_filing()
    calls = {"n": 0}

    def _flaky(request: LLMRequest[Any], **kwargs: object) -> LLMResponse[Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise SchemaValidationError(
                "not json", raw_text="nope", input_tokens=7, output_tokens=3
            )
        return _honest_model(request, **kwargs)

    seen = _install(monkeypatch, parsed, _flaky)
    outcome = engine.extract_document(_doc(), run_id=_RUN_ID, settings=_settings(tmp_path))

    assert len(seen) == 3
    # The failed chunk resolved nothing, so the next one asks for every field again.
    assert len(_requested(seen[1])) == 6
    verified = {v.field_path for v in outcome.verified_fields}
    assert {"company_name", "cik", "filing_date", "cash_equivalents"} <= verified
    review = {item.field_path: item for item in outcome.review_items}
    assert "total_revenue" in review
    assert review["total_revenue"].reason_code in {
        ReasonCode.SCHEMA_INVALID,
        ReasonCode.LLM_REFUSED,
    }
    assert outcome.status == "partial"
    assert outcome.token_input == 207
    assert outcome.error_detail is not None


def test_refused_chunk_is_recorded_without_aborting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parsed = _long_filing()
    calls = {"n": 0}

    def _refusing(request: LLMRequest[Any], **kwargs: object) -> LLMResponse[Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ProviderRefusalError("policy", input_tokens=5, output_tokens=0)
        return _honest_model(request, **kwargs)

    _install(monkeypatch, parsed, _refusing)
    outcome = engine.extract_document(_doc(), run_id=_RUN_ID, settings=_settings(tmp_path))
    verified = {v.field_path for v in outcome.verified_fields}
    assert {"company_name", "cik", "filing_date", "cash_equivalents"} <= verified
    assert outcome.status == "partial"


def test_provider_outage_in_a_chunk_fails_the_document_like_before(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parsed = _long_filing()

    def _down(request: LLMRequest[Any], **kwargs: object) -> LLMResponse[Any]:
        del kwargs
        raise RateLimitError("429", retry_after_s=1.0)

    _install(monkeypatch, parsed, _down)
    outcome = engine.extract_document(_doc(), run_id=_RUN_ID, settings=_settings(tmp_path))
    assert outcome.status == "failed"
    assert outcome.verified_fields == []
    assert {i.reason_code for i in outcome.review_items} == {ReasonCode.LLM_ERROR}
    assert len(outcome.review_items) == 6


def test_unverifiable_value_stays_in_review_and_is_asked_again_later(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parsed = _long_filing()
    calls = {"n": 0}

    def _wrong_first(request: LLMRequest[Any], **kwargs: object) -> LLMResponse[Any]:
        calls["n"] += 1
        response = _honest_model(request, **kwargs)
        if calls["n"] == 1:
            fields = [
                f.model_copy(update={"value": "999.00"}) if f.field_path == "total_revenue" else f
                for f in response.parsed.fields
            ]
            return _response(request, ExtractionOutput(fields=fields))
        return response

    seen = _install(monkeypatch, parsed, _wrong_first)
    outcome = engine.extract_document(_doc(), run_id=_RUN_ID, settings=_settings(tmp_path))
    assert "total_revenue" in _requested(seen[1])
    verified = {v.field_path for v in outcome.verified_fields}
    assert verified == set(_ANSWERS) - {"total_revenue"}
    assert [i.field_path for i in outcome.review_items] == ["total_revenue"]
    # The rejection that carries the proposed value beats later plain refusals.
    assert outcome.review_items[0].reason_code == ReasonCode.VALUE_MISMATCH


def test_small_document_keeps_the_single_request_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parsed = _long_filing(page_count=3, statements=(2, 3))
    seen = _install(monkeypatch, parsed, _honest_model)
    outcome = engine.extract_document(
        _doc(), run_id=_RUN_ID, settings=_settings(tmp_path, extract_max_pages_selected=12)
    )
    assert len(seen) == 1
    assert len(_requested(seen[0])) == 6
    assert ":chunk:" not in str(seen[0].idempotency_key)
    assert "Scale context" not in seen[0].messages[1].content
    assert outcome.status == "completed"


def test_chunking_can_be_disabled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    parsed = _long_filing()
    seen = _install(monkeypatch, parsed, _honest_model)
    engine.extract_document(
        _doc(), run_id=_RUN_ID, settings=_settings(tmp_path, extract_chunking_enabled=False)
    )
    assert all(":chunk:" not in str(r.idempotency_key) for r in seen)


def test_chunk_request_budget_is_enforced(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    parsed = _long_filing()
    _install(monkeypatch, parsed, _honest_model)
    monkeypatch.setattr(engine, "MAX_BATCH_REQUESTS", 1)
    with pytest.raises(ExtractionBudgetError):
        engine.extract_document(
            _doc(),
            run_id=_RUN_ID,
            settings=_settings(tmp_path, extract_chunk_max_pages=1),
        )


def test_settings_defaults_and_adapter_forwarding(tmp_path: Path) -> None:
    settings = ExtractSettings(
        env="ci", database_url=SecretStr("postgresql://u:p@localhost:1/x"), data_dir=tmp_path
    )
    assert settings.extract_chunking_enabled is True
    assert settings.extract_chunk_max_chars == 40_000
    assert settings.extract_chunk_max_pages == 4
    assert settings.extract_max_pages_selected == 6
    assert settings.extract_optional_field_chunks == 2
    assert settings.extract_page_score_cutoff == 0.3
    assert settings.extract_json_repair_retry is True
    forwarded = _settings(
        tmp_path,
        extract_json_repair_retry=False,
        extract_structured_output_overrides="openai_compatible=native",
    ).to_llm_adapter_settings()
    assert forwarded.json_repair_retry is False
    assert forwarded.structured_output_overrides == "openai_compatible=native"


def test_weak_json_provider_end_to_end_with_fenced_replies_and_one_repair(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Weak-JSON endpoint: prose-wrapped JSON, one broken reply repaired, still verified."""
    parsed = _long_filing()
    monkeypatch.setattr(engine, "parse_verified_document", lambda *a, **k: parsed)

    def _offline(request: LLMRequest[Any], settings: Any, **_: object) -> LLMResponse[Any]:
        return call_structured(request, settings=settings.model_copy(update={"database_url": None}))

    monkeypatch.setattr(engine, "call_structured", _offline)
    state = {"chat": 0}

    def _handler(http_request: httpx.Request) -> httpx.Response:
        state["chat"] += 1
        body = json.loads(http_request.content)
        system = body["messages"][0]["content"]
        content = body["messages"][1]["content"]
        is_repair = body["messages"][-1]["role"] == "user" and len(body["messages"]) > 2
        paths = _FIELD_LINE_RE.findall(system)
        fields = []
        for path in paths:
            value, phrase = _ANSWERS[path]
            citation = _citation(content, phrase)
            if citation is not None:
                fields.append(
                    {
                        "field_path": path,
                        "value": value,
                        "currency": "USD"
                        if "revenue" in path or "income" in path or "cash" in path
                        else None,
                        "citation": citation.model_dump(),
                    }
                )
        payload = json.dumps({"fields": fields})
        if state["chat"] == 1:
            text = "I could not follow the format"  # invalid, forces the repair call
        elif is_repair:
            text = f"```json\n{payload}\n```"
        else:
            text = f"Here is the extraction:\n{payload}\nLet me know if you need more."
        return httpx.Response(
            200,
            json={
                "id": f"chat_{state['chat']}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "compat-test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": text},
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            },
        )

    settings = _settings(
        tmp_path,
        llm_provider="openai_compatible",
        llm_model="compat-test",
    )
    with respx.mock as mock:
        mock.post("https://llm.example.test/v1/chat/completions").mock(side_effect=_handler)
        outcome = engine.extract_document(_doc(), run_id=uuid4(), settings=settings)

    assert outcome.status == "completed"
    assert {v.field_path for v in outcome.verified_fields} == set(_ANSWERS)
    assert state["chat"] == 4  # three chunks plus one repair call


def test_rate_limited_chunk_is_isolated_and_later_chunks_still_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parsed = _long_filing()
    calls = {"n": 0}

    def _limited_once(request: LLMRequest[Any], **kwargs: object) -> LLMResponse[Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RateLimitError("429 exhausted", retry_after_s=30.0)
        return _honest_model(request, **kwargs)

    seen = _install(monkeypatch, parsed, _limited_once)
    outcome = engine.extract_document(_doc(), run_id=_RUN_ID, settings=_settings(tmp_path))

    assert len(seen) == 3
    assert outcome.status != "failed"
    verified = {v.field_path for v in outcome.verified_fields}
    assert {"company_name", "cik", "filing_date", "cash_equivalents"} <= verified
    review = {item.field_path for item in outcome.review_items}
    assert review == set(_ANSWERS) - verified
    assert outcome.error_detail is not None


def test_pacing_settings_defaults_and_adapter_forwarding(tmp_path: Path) -> None:
    defaults = _settings(tmp_path).to_llm_adapter_settings()
    assert defaults.requests_per_minute == 0
    assert defaults.rate_limit_max_retries == 8
    assert defaults.retry_max_total_wait_s == 180.0
    tuned = _settings(
        tmp_path,
        extract_requests_per_minute=10,
        extract_retry_backoff_cap_s=45.0,
        extract_retry_max_total_wait_s=240.0,
        extract_rate_limit_max_retries=12,
        extract_html_page_max_chars=6_000,
    )
    forwarded = tuned.to_llm_adapter_settings()
    assert forwarded.requests_per_minute == 10
    assert forwarded.retry_backoff_cap_s == 45.0
    assert forwarded.retry_max_total_wait_s == 240.0
    assert forwarded.rate_limit_max_retries == 12
    assert tuned.extract_html_page_max_chars == 6_000


def test_single_huge_html_page_is_split_and_the_statement_subpage_is_selected(
    tmp_path: Path,
) -> None:
    from core_verify import parse_document

    filler = "".join(
        f"<p>Paragraph {i} " + "competition supply chain disruption " * 20 + "</p>"
        for i in range(120)
    )
    statement = (
        "<p>CONSOLIDATED STATEMENTS OF OPERATIONS</p><p>(in millions)</p>"
        "<table><tr><th>Item</th><th>2025</th></tr>"
        "<tr><td>Total revenues</td><td>$482.5</td></tr>"
        "<tr><td>Operating income</td><td>$74.1</td></tr></table>"
    )
    path = tmp_path / "filing.html"
    path.write_text(
        f"<html><body><p>FORM 10-K Meridian Orbital Technologies Inc.</p>{filler}"
        f"{statement}{filler}</body></html>",
        encoding="utf-8",
    )
    parsed = parse_document(path, _DOC_ID, cache_dir=tmp_path / "cache", html_page_max_chars=8_000)
    assert parsed.page_count > 12
    selected = select_pages(parsed, get_doc_type("sec_filing"), max_pages=6)
    table_page = next(p for p in parsed.pages if "Total revenues" in p.text)
    assert table_page.page_num in {item.page_num for item in selected}
    assert "(in millions)" in table_page.text
    chunks = plan_chunks(parsed, selected, max_chars=40_000, max_pages=4)
    assert all(len(c.page_nums) >= 1 for c in chunks)
    assert max(len(p.text) for p in parsed.pages) < 8_500
