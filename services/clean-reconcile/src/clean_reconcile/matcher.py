import json
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID, uuid5

from rapidfuzz import fuzz

from clean_reconcile.config import CleanReconcileSettings
from clean_reconcile.models import (
    CandidateEntity,
    EntityMatchDecision,
    LoadedRecord,
    MatchBreakdown,
    MatchMethod,
    MatchOutcome,
    QuarantinedRow,
    ReasonCode,
    RegistryEntry,
    ValidatedRow,
)
from clean_reconcile.schemas.base import ReconciliationSchema
from llm_adapter import AdapterError, LLMAdapterSettings, LLMRequest, Message, call_structured

_AUTO_MATCH_THRESHOLD = 90.0
_LLM_BAND_LOW = 70.0
_MIN_MARGIN = 5.0
_MAX_CANDIDATES = 5


@dataclass(slots=True)
class _Resolution:
    matched_entity_id: int | None
    match_method: MatchMethod | None
    match_score: Decimal | None
    quarantine_reason: ReasonCode | None
    quarantine_detail: str | None


def _build_norm_index(
    entries: list[RegistryEntry],
    normalize_name: Callable[[str], str],
) -> tuple[dict[str, list[RegistryEntry]], list[tuple[RegistryEntry, tuple[str, ...]]]]:
    exact_index: dict[str, list[RegistryEntry]] = {}
    searchable: list[tuple[RegistryEntry, tuple[str, ...]]] = []

    for entry in entries:
        variants: list[str] = []
        canonical_norm = normalize_name(entry.canonical_name)
        if canonical_norm:
            variants.append(canonical_norm)
        stored_norm = normalize_name(entry.normalized_name) if entry.normalized_name else ""
        if stored_norm and stored_norm not in variants:
            variants.append(stored_norm)

        for variant in variants:
            bucket = exact_index.setdefault(variant, [])
            if entry not in bucket:
                bucket.append(entry)
        if variants:
            searchable.append((entry, tuple(variants)))

    return exact_index, searchable


def _score_candidates(
    query_norm: str,
    searchable: list[tuple[RegistryEntry, tuple[str, ...]]],
) -> list[tuple[float, RegistryEntry]]:
    scored: list[tuple[float, RegistryEntry]] = []
    for entry, variants in searchable:
        best_score = max(float(fuzz.token_sort_ratio(query_norm, variant)) for variant in variants)
        scored.append((best_score, entry))
    scored.sort(key=lambda item: (-item[0], item[1].entity_id))
    return scored


def _resolve_with_llm(
    *,
    raw_label: str,
    candidates: list[CandidateEntity],
    tie_breaker_system_prompt: str,
    settings: CleanReconcileSettings,
    run_id: UUID,
    idempotency_key: str,
) -> tuple[_Resolution, int, Decimal]:
    allowed_ids = {cand.entity_id for cand in candidates}
    prompt_payload = {
        "raw_label": raw_label,
        "candidates": [cand.model_dump() for cand in candidates],
    }
    request = LLMRequest[EntityMatchDecision](
        provider=settings.llm_provider,
        model=settings.llm_model,
        messages=[
            Message(role="system", content=tie_breaker_system_prompt),
            Message(role="user", content=json.dumps(prompt_payload, ensure_ascii=False)),
        ],
        response_schema=EntityMatchDecision,
        temperature=0.0,
        max_tokens=256,
        caller_service="clean-reconcile",
        run_id=run_id,
        idempotency_key=idempotency_key,
    )
    llm_settings = LLMAdapterSettings(
        database_url=settings.database_url,
        env=settings.env,
        log_level=settings.log_level,
    )
    try:
        response = call_structured(request, settings=llm_settings)
    except AdapterError as exc:
        return (
            _Resolution(
                matched_entity_id=None,
                match_method=None,
                match_score=None,
                quarantine_reason="AMBIGUOUS_MATCH_UNRESOLVED",
                quarantine_detail=f"LLM tie-breaker error ({type(exc).__name__}): {exc}",
            ),
            0,
            Decimal("0"),
        )

    cost = response.usage.estimated_cost_usd
    decision = response.parsed
    selected_id = decision.selected_entity_id
    if selected_id is None:
        return (
            _Resolution(
                matched_entity_id=None,
                match_method=None,
                match_score=None,
                quarantine_reason="AMBIGUOUS_MATCH_UNRESOLVED",
                quarantine_detail=f"LLM returned no match: {decision.rationale}",
            ),
            1,
            cost,
        )

    if selected_id not in allowed_ids:
        return (
            _Resolution(
                matched_entity_id=None,
                match_method=None,
                match_score=None,
                quarantine_reason="AMBIGUOUS_MATCH_UNRESOLVED",
                quarantine_detail=(
                    f"LLM returned entity_id {selected_id} outside supplied candidates "
                    f"{sorted(allowed_ids)}"
                ),
            ),
            1,
            cost,
        )

    clamped_score = min(max(decision.confidence * 100.0, 0.0), 100.0)
    return (
        _Resolution(
            matched_entity_id=selected_id,
            match_method="llm",
            match_score=Decimal(f"{clamped_score:.2f}"),
            quarantine_reason=None,
            quarantine_detail=None,
        ),
        1,
        cost,
    )


def _match_single_label(
    *,
    raw_label: str,
    exact_index: dict[str, list[RegistryEntry]],
    searchable: list[tuple[RegistryEntry, tuple[str, ...]]],
    schema: ReconciliationSchema,
    settings: CleanReconcileSettings,
    run_id: UUID,
    idempotency_key: str,
) -> tuple[_Resolution, int, Decimal]:
    if not searchable:
        return (
            _Resolution(
                matched_entity_id=None,
                match_method=None,
                match_score=None,
                quarantine_reason="NO_REGISTRY_MATCH",
                quarantine_detail="Reference registry has zero entries",
            ),
            0,
            Decimal("0"),
        )

    query_norm = schema.normalize_name(raw_label)
    if not query_norm:
        return (
            _Resolution(
                matched_entity_id=None,
                match_method=None,
                match_score=None,
                quarantine_reason="NO_REGISTRY_MATCH",
                quarantine_detail=f"Entity label {raw_label!r} normalized to empty string",
            ),
            0,
            Decimal("0"),
        )

    exact_matches = exact_index.get(query_norm, [])
    if len(exact_matches) == 1:
        return (
            _Resolution(
                matched_entity_id=exact_matches[0].entity_id,
                match_method="exact",
                match_score=Decimal("100.00"),
                quarantine_reason=None,
                quarantine_detail=None,
            ),
            0,
            Decimal("0"),
        )

    if len(exact_matches) > 1:
        candidates = [
            CandidateEntity(
                entity_id=entry.entity_id,
                canonical_name=entry.canonical_name,
                context=entry.context,
            )
            for entry in exact_matches[:_MAX_CANDIDATES]
        ]
        return _resolve_with_llm(
            raw_label=raw_label,
            candidates=candidates,
            tie_breaker_system_prompt=schema.tie_breaker_system_prompt,
            settings=settings,
            run_id=run_id,
            idempotency_key=idempotency_key,
        )

    scored = _score_candidates(query_norm, searchable)
    top1_score, top1_entry = scored[0]
    top2_score = scored[1][0] if len(scored) > 1 else 0.0
    margin = top1_score - top2_score

    if top1_score < _LLM_BAND_LOW:
        return (
            _Resolution(
                matched_entity_id=None,
                match_method=None,
                match_score=None,
                quarantine_reason="NO_REGISTRY_MATCH",
                quarantine_detail=(
                    f"Best RapidFuzz score {top1_score:.2f} below threshold {_LLM_BAND_LOW:.0f} "
                    f"for {raw_label!r}"
                ),
            ),
            0,
            Decimal("0"),
        )

    if top1_score >= _AUTO_MATCH_THRESHOLD and margin >= _MIN_MARGIN:
        return (
            _Resolution(
                matched_entity_id=top1_entry.entity_id,
                match_method="rapidfuzz",
                match_score=Decimal(f"{top1_score:.2f}"),
                quarantine_reason=None,
                quarantine_detail=None,
            ),
            0,
            Decimal("0"),
        )

    candidates = [
        CandidateEntity(
            entity_id=entry.entity_id,
            canonical_name=entry.canonical_name,
            context=entry.context,
        )
        for _score, entry in scored[:_MAX_CANDIDATES]
    ]
    return _resolve_with_llm(
        raw_label=raw_label,
        candidates=candidates,
        tie_breaker_system_prompt=schema.tie_breaker_system_prompt,
        settings=settings,
        run_id=run_id,
        idempotency_key=idempotency_key,
    )


def reconcile_rows(
    validated_rows: list[ValidatedRow],
    registry_entries: list[RegistryEntry],
    *,
    schema: ReconciliationSchema,
    batch_id: UUID,
    run_id: UUID,
    settings: CleanReconcileSettings,
) -> MatchOutcome:
    """Reconcile validated rows against registry entries with exact, RapidFuzz, and LLM."""
    exact_index, searchable = _build_norm_index(registry_entries, schema.normalize_name)
    cache: dict[str, _Resolution] = {}
    loaded: list[LoadedRecord] = []
    quarantined: list[QuarantinedRow] = []
    counts: dict[MatchMethod, int] = {"exact": 0, "rapidfuzz": 0, "llm": 0}
    llm_calls = 0
    llm_cost_usd = Decimal("0")

    for row in validated_rows:
        resolution = cache.get(row.raw_label)
        if resolution is None:
            resolution, calls_delta, cost_delta = _match_single_label(
                raw_label=row.raw_label,
                exact_index=exact_index,
                searchable=searchable,
                schema=schema,
                settings=settings,
                run_id=run_id,
                idempotency_key=f"{run_id}:{batch_id}:{row.source_row_num}",
            )
            cache[row.raw_label] = resolution
            llm_calls += calls_delta
            llm_cost_usd += cost_delta

        if (
            resolution.matched_entity_id is None
            or resolution.match_method is None
            or resolution.match_score is None
        ):
            reason = resolution.quarantine_reason or "AMBIGUOUS_MATCH_UNRESOLVED"
            detail = resolution.quarantine_detail or "Entity reconciliation unresolved"
            quarantined.append(
                QuarantinedRow(
                    source_row_num=row.source_row_num,
                    reason_code=reason,
                    reason_detail=detail,
                    raw_payload=row.raw_payload,
                )
            )
            continue

        counts[resolution.match_method] += 1
        loaded.append(
            LoadedRecord(
                record_id=uuid5(batch_id, str(row.source_row_num)),
                batch_id=batch_id,
                source_row_num=row.source_row_num,
                raw_label=row.raw_label,
                matched_entity_id=resolution.matched_entity_id,
                match_method=resolution.match_method,
                match_score=resolution.match_score,
                amount_minor_units=row.amount_minor_units,
                currency=row.currency,
                txn_date=row.txn_date,
                source_pointer=row.source_pointer,
            )
        )

    return MatchOutcome(
        loaded=loaded,
        quarantined=quarantined,
        match_breakdown=MatchBreakdown(
            exact=counts["exact"],
            rapidfuzz=counts["rapidfuzz"],
            llm=counts["llm"],
        ),
        llm_calls=llm_calls,
        llm_cost_usd=llm_cost_usd,
    )
