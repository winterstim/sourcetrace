import json
from datetime import date
from decimal import Decimal
from uuid import uuid4

import pytest
from pydantic import SecretStr

from clean_reconcile.config import CleanReconcileSettings
from clean_reconcile.matcher import reconcile_rows
from clean_reconcile.models import EntityMatchDecision, RegistryEntry, ValidatedRow
from clean_reconcile.schemas import get_schema, normalize_company_label
from llm_adapter import (
    AdapterError,
    LLMAdapterSettings,
    LLMRequest,
    LLMResponse,
    ProviderRefusalError,
    TokenUsage,
)


def _make_settings() -> CleanReconcileSettings:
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


def _make_row(row_num: int, label: str) -> ValidatedRow:
    return ValidatedRow(
        source_row_num=row_num,
        raw_label=label,
        amount_minor_units=10000,
        currency="USD",
        txn_date=date(2026, 1, 5),
        source_pointer=f"row:{row_num}",
        raw_payload={"company_name": label},
    )


def _mock_llm_response(decision: EntityMatchDecision) -> LLMResponse[EntityMatchDecision]:
    return LLMResponse[EntityMatchDecision](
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


def test_normalize_company_label_folds_unicode_punctuation_and_suffixes() -> None:
    assert normalize_company_label("  ACME   LOGISTICS, LTD. ") == "acme logistics"
    assert normalize_company_label("Beacon Health Systems L.L.C.") == "beacon health systems"
    assert normalize_company_label("Café & Co., Inc.") == "cafe and"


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
        schema=get_schema("company_ledger"),
        batch_id=uuid4(),
        run_id=uuid4(),
        settings=_make_settings(),
    )

    assert outcome.llm_calls == 0
    assert outcome.match_breakdown.exact == 1
    assert outcome.match_breakdown.rapidfuzz == 1
    assert outcome.match_breakdown.llm == 0
    assert len(outcome.loaded) == 2
    assert outcome.loaded[0].matched_entity_id == 2
    assert outcome.loaded[0].match_method == "exact"
    assert outcome.loaded[1].matched_entity_id == 1
    assert outcome.loaded[1].match_method == "rapidfuzz"
    assert len(outcome.quarantined) == 1
    assert outcome.quarantined[0].reason_code == "NO_REGISTRY_MATCH"


def test_reconcile_ambiguous_band_calls_llm_with_minimal_payload_and_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_requests: list[LLMRequest[EntityMatchDecision]] = []
    captured_settings: list[LLMAdapterSettings | None] = []

    def _fake_call(
        request: LLMRequest[EntityMatchDecision],
        *,
        settings: LLMAdapterSettings | None = None,
    ) -> LLMResponse[EntityMatchDecision]:
        captured_requests.append(request)
        captured_settings.append(settings)
        return _mock_llm_response(
            EntityMatchDecision(
                selected_entity_id=4,
                confidence=0.92,
                rationale="Closest registry match",
            )
        )

    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_call)

    cfg = _make_settings()
    outcome = reconcile_rows(
        [_make_row(1, "Pinnacle Cloud")],
        _make_registry(),
        schema=get_schema("company_ledger"),
        batch_id=uuid4(),
        run_id=uuid4(),
        settings=cfg,
    )

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.temperature == 0.0
    assert req.max_tokens == 256
    assert req.caller_service == "clean-reconcile"
    payload = json.loads(req.messages[1].content)
    assert set(payload.keys()) == {"raw_label", "candidates"}
    assert len(payload["candidates"]) == 5
    for cand in payload["candidates"]:
        assert set(cand.keys()) == {"entity_id", "canonical_name", "context"}

    passed_settings = captured_settings[0]
    assert isinstance(passed_settings, LLMAdapterSettings)
    assert passed_settings.database_url == cfg.database_url
    assert passed_settings.env == cfg.env
    assert passed_settings.log_level == cfg.log_level

    assert outcome.llm_calls == 1
    assert outcome.llm_cost_usd == Decimal("0.000250")
    assert outcome.match_breakdown.llm == 1
    assert outcome.loaded[0].matched_entity_id == 4
    assert outcome.loaded[0].match_method == "llm"


def test_reconcile_rejects_hallucinated_id_none_and_adapter_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter(
        [
            _mock_llm_response(
                EntityMatchDecision(
                    selected_entity_id=9999,
                    confidence=0.8,
                    rationale="Hallucinated",
                )
            ),
            _mock_llm_response(
                EntityMatchDecision(selected_entity_id=None, confidence=0.2, rationale="Unsure")
            ),
        ]
    )

    def _fake_call(
        _request: LLMRequest[EntityMatchDecision],
        *,
        settings: LLMAdapterSettings | None = None,
    ) -> LLMResponse[EntityMatchDecision]:
        del settings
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
        schema=get_schema("company_ledger"),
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
    captured: list[LLMRequest[EntityMatchDecision]] = []

    def _fake_call(
        request: LLMRequest[EntityMatchDecision],
        *,
        settings: LLMAdapterSettings | None = None,
    ) -> LLMResponse[EntityMatchDecision]:
        del settings
        captured.append(request)
        return _mock_llm_response(
            EntityMatchDecision(
                selected_entity_id=2,
                confidence=0.88,
                rationale="Matches Atlas Cloud Core",
            )
        )

    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_call)

    outcome = reconcile_rows(
        [_make_row(1, "Atlas Cloud Cor")],
        large_registry,
        schema=get_schema("company_ledger"),
        batch_id=uuid4(),
        run_id=uuid4(),
        settings=_make_settings(),
    )

    assert len(captured) == 1
    payload = json.loads(captured[0].messages[1].content)
    assert len(payload["candidates"]) == 5
    assert outcome.llm_calls == 1
    assert outcome.loaded[0].matched_entity_id == 2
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

    def _fake_call(
        _request: LLMRequest[EntityMatchDecision],
        *,
        settings: LLMAdapterSettings | None = None,
    ) -> LLMResponse[EntityMatchDecision]:
        del settings
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _mock_llm_response(
                EntityMatchDecision(
                    selected_entity_id=6,
                    confidence=0.95,
                    rationale="Hallucinated out-of-band registry ID",
                )
            )
        raise AdapterError("Upstream 503 error")

    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_call)

    outcome = reconcile_rows(
        [_make_row(1, "Atlas Cloud Cor"), _make_row(2, "Atlas Cloud Cor")],
        large_registry,
        schema=get_schema("company_ledger"),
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
