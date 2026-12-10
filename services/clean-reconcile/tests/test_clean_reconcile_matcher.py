import json
from datetime import date
from decimal import Decimal
from uuid import uuid4

import pytest

from clean_reconcile.config import CleanReconcileSettings
from clean_reconcile.matcher import normalize_entity_name, reconcile_rows
from clean_reconcile.models import MatchDecision, RegistryEntry, ValidatedRow
from llm_adapter import AdapterError, LLMRequest, LLMResponse, ProviderRefusalError, TokenUsage


def _make_settings() -> CleanReconcileSettings:
    from pydantic import SecretStr

    return CleanReconcileSettings(
        env="ci",
        database_url=SecretStr("postgres://postgres:postgres@localhost:5432/unused"),
        llm_provider="openai",
        llm_model="gpt-4o-mini",
    )


def _make_registry() -> list[RegistryEntry]:
    return [
        RegistryEntry(1, "Northwind Trading Inc.", "northwind trading", "US"),
        RegistryEntry(2, "Acme Logistics Ltd", "acme logistics", "UK"),
        RegistryEntry(3, "Beacon Health Systems LLC", "beacon health systems", "US"),
        RegistryEntry(4, "Pinnacle Cloud Systems Inc.", "pinnacle cloud systems", "US"),
        RegistryEntry(5, "Pinnacle Cloud Holdings Ltd", "pinnacle cloud holdings", "UK"),
    ]


def _make_row(row_num: int, company: str) -> ValidatedRow:
    return ValidatedRow(
        source_row_num=row_num,
        raw_company_name=company,
        amount_minor_units=10000,
        currency="USD",
        txn_date=date(2026, 1, 5),
        source_pointer=f"row:{row_num}",
        raw_payload={"company_name": company},
    )


def _mock_llm_response(decision: MatchDecision) -> LLMResponse[MatchDecision]:
    return LLMResponse[MatchDecision](
        parsed=decision,
        raw_text=decision.model_dump_json(),
        provider="openai",
        model="gpt-4o-mini",
        provider_request_id="req_test",
        usage=TokenUsage(
            input_tokens=50,
            output_tokens=20,
            cached_input_tokens=0,
            total_tokens=70,
            estimated_cost_usd=Decimal("0.000250"),
            pricing_version="2026-12-09",
        ),
        latency_ms=12,
        attempts=1,
        prompt_sha256="a" * 64,
    )


def test_normalize_entity_name_folds_unicode_punctuation_and_suffixes() -> None:
    assert normalize_entity_name("  ACME   LOGISTICS, LTD. ") == "acme logistics"
    assert normalize_entity_name("Beacon Health Systems L.L.C.") == "beacon health systems"
    assert normalize_entity_name("Café & Co., Inc.") == "cafe and"


def test_reconcile_exact_rapidfuzz_and_no_match_without_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_if_called(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("LLM tie-breaker should not be called for non-ambiguous rows")

    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fail_if_called)

    rows = [
        _make_row(1, "  ACME   LOGISTICS, LTD. "),
        _make_row(2, "Northwind Tradng Corp"),
        _make_row(3, "Zeta Quantum Orbital Dynamics"),
    ]
    outcome = reconcile_rows(
        rows,
        _make_registry(),
        batch_id=uuid4(),
        run_id=uuid4(),
        settings=_make_settings(),
    )

    assert outcome.llm_calls == 0
    assert outcome.match_breakdown.exact == 1
    assert outcome.match_breakdown.rapidfuzz == 1
    assert outcome.match_breakdown.llm == 0
    assert len(outcome.loaded) == 2
    assert outcome.loaded[0].matched_company_id == 2
    assert outcome.loaded[0].match_method == "exact"
    assert outcome.loaded[1].matched_company_id == 1
    assert outcome.loaded[1].match_method == "rapidfuzz"
    assert len(outcome.quarantined) == 1
    assert outcome.quarantined[0].reason_code == "NO_REGISTRY_MATCH"


def test_reconcile_ambiguous_band_calls_llm_with_minimal_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_requests: list[LLMRequest[MatchDecision]] = []

    def _fake_call(request: LLMRequest[MatchDecision]) -> LLMResponse[MatchDecision]:
        captured_requests.append(request)
        return _mock_llm_response(
            MatchDecision(
                selected_company_id=4,
                confidence=0.92,
                rationale="Closest corporate match",
            )
        )

    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_call)

    outcome = reconcile_rows(
        [_make_row(1, "Pinnacle Cloud")],
        _make_registry(),
        batch_id=uuid4(),
        run_id=uuid4(),
        settings=_make_settings(),
    )

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.temperature == 0.0
    assert req.max_tokens == 256
    assert req.caller_service == "clean-reconcile"
    payload = json.loads(req.messages[1].content)
    assert set(payload.keys()) == {"raw_company_name", "candidates"}
    assert len(payload["candidates"]) == 5
    for cand in payload["candidates"]:
        assert set(cand.keys()) == {"company_id", "legal_name", "jurisdiction"}

    assert outcome.llm_calls == 1
    assert outcome.llm_cost_usd == Decimal("0.000250")
    assert outcome.match_breakdown.llm == 1
    assert outcome.loaded[0].matched_company_id == 4
    assert outcome.loaded[0].match_method == "llm"


def test_reconcile_rejects_hallucinated_id_none_and_adapter_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter(
        [
            _mock_llm_response(
                MatchDecision(selected_company_id=9999, confidence=0.8, rationale="Hallucinated")
            ),
            _mock_llm_response(
                MatchDecision(selected_company_id=None, confidence=0.2, rationale="Unsure")
            ),
        ]
    )

    def _fake_call(_request: LLMRequest[MatchDecision]) -> LLMResponse[MatchDecision]:
        try:
            return next(responses)
        except StopIteration:
            raise ProviderRefusalError("Content filtered") from None

    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_call)

    rows = [
        _make_row(1, "Pinnacle Cloud"),
        _make_row(2, "Pinnacle Holdings"),
        _make_row(3, "Northwind Trd"),
    ]
    outcome = reconcile_rows(
        rows,
        _make_registry(),
        batch_id=uuid4(),
        run_id=uuid4(),
        settings=_make_settings(),
    )

    assert len(outcome.loaded) == 0
    assert len(outcome.quarantined) == 3
    assert [q.reason_code for q in outcome.quarantined] == [
        "AMBIGUOUS_MATCH_UNRESOLVED",
        "AMBIGUOUS_MATCH_UNRESOLVED",
        "AMBIGUOUS_MATCH_UNRESOLVED",
    ]
    assert "outside supplied candidates" in outcome.quarantined[0].reason_detail
    assert outcome.llm_calls == 2


def test_reconcile_high_score_narrow_margin_escalates_top_5_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    large_registry = [
        RegistryEntry(1, "Atlas Cloud Cora Ltd", "atlas cloud cora", "US"),
        RegistryEntry(2, "Atlas Cloud Core Ltd", "atlas cloud core", "UK"),
        RegistryEntry(3, "Atlas Cloud Systems Inc.", "atlas cloud systems", "US"),
        RegistryEntry(4, "Atlas Cloud Services LLC", "atlas cloud services", "US"),
        RegistryEntry(5, "Atlas Cloud Holdings Ltd", "atlas cloud holdings", "UK"),
        RegistryEntry(6, "Beacon Health Systems LLC", "beacon health systems", "US"),
        RegistryEntry(7, "Northwind Trading Inc.", "northwind trading", "US"),
        RegistryEntry(8, "Zenith Orbital Dynamics Inc.", "zenith orbital dynamics", "US"),
    ]
    captured: list[LLMRequest[MatchDecision]] = []

    def _fake_call(request: LLMRequest[MatchDecision]) -> LLMResponse[MatchDecision]:
        captured.append(request)
        return _mock_llm_response(
            MatchDecision(
                selected_company_id=2,
                confidence=0.88,
                rationale="Matches Atlas Cloud Core",
            )
        )

    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_call)

    outcome = reconcile_rows(
        [_make_row(1, "Atlas Cloud Cor")],
        large_registry,
        batch_id=uuid4(),
        run_id=uuid4(),
        settings=_make_settings(),
    )

    assert len(captured) == 1
    payload = json.loads(captured[0].messages[1].content)
    assert len(payload["candidates"]) == 5
    assert outcome.llm_calls == 1
    assert outcome.loaded[0].matched_company_id == 2
    assert outcome.loaded[0].match_method == "llm"


def test_reconcile_allowlist_guard_rejects_registry_id_outside_top_5_and_adapter_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    large_registry = [
        RegistryEntry(1, "Atlas Cloud Cora Ltd", "atlas cloud cora", "US"),
        RegistryEntry(2, "Atlas Cloud Core Ltd", "atlas cloud core", "UK"),
        RegistryEntry(3, "Atlas Cloud Systems Inc.", "atlas cloud systems", "US"),
        RegistryEntry(4, "Atlas Cloud Services LLC", "atlas cloud services", "US"),
        RegistryEntry(5, "Atlas Cloud Holdings Ltd", "atlas cloud holdings", "UK"),
        RegistryEntry(6, "Zenith Orbital Dynamics Inc.", "zenith orbital dynamics", "US"),
    ]
    call_count = 0

    def _fake_call(_request: LLMRequest[MatchDecision]) -> LLMResponse[MatchDecision]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # ID 6 exists in the registry, but is NOT in the supplied top-5 candidates.
            return _mock_llm_response(
                MatchDecision(
                    selected_company_id=6,
                    confidence=0.95,
                    rationale="Hallucinated out-of-band registry ID",
                )
            )
        raise AdapterError("Upstream 503 error")

    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_call)

    outcome = reconcile_rows(
        [_make_row(1, "Atlas Cloud Cor"), _make_row(2, "Atlas Cloud Cor")],
        large_registry,
        batch_id=uuid4(),
        run_id=uuid4(),
        settings=_make_settings(),
    )

    assert len(outcome.loaded) == 0
    assert len(outcome.quarantined) == 2
    assert [q.reason_code for q in outcome.quarantined] == [
        "AMBIGUOUS_MATCH_UNRESOLVED",
        "AMBIGUOUS_MATCH_UNRESOLVED",
    ]
    assert "outside supplied candidates" in outcome.quarantined[0].reason_detail
