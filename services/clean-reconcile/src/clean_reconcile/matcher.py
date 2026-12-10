import json
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid5

import psycopg
from rapidfuzz import fuzz

from clean_reconcile.config import CleanReconcileSettings
from clean_reconcile.models import (
    CandidateEntity,
    LoadedRecord,
    MatchBreakdown,
    MatchDecision,
    MatchMethod,
    MatchOutcome,
    QuarantinedRow,
    ReasonCode,
    RegistryEntry,
    ValidatedRow,
)
from llm_adapter import AdapterError, LLMRequest, Message, call_structured

_DOTTED_ABBREV_RE = re.compile(r"\b(?:[a-z]\.){2,}[a-z]?\.?")
_NON_ALNUM_RE = re.compile(r"[^\w\s]|_")
_MULTI_SPACE_RE = re.compile(r"\s+")

_LEGAL_SUFFIXES = frozenset(
    {
        "ag",
        "bv",
        "co",
        "company",
        "corp",
        "corporation",
        "gmbh",
        "inc",
        "incorporated",
        "limited",
        "llc",
        "llp",
        "lp",
        "ltd",
        "nv",
        "plc",
        "pty",
        "sa",
        "sarl",
    }
)

_AUTO_MATCH_THRESHOLD = 90.0
_LLM_BAND_LOW = 70.0
_MIN_MARGIN = 5.0
_MAX_CANDIDATES = 5

_TIE_BREAKER_SYSTEM_PROMPT = (
    "You are an entity reconciliation tie-breaker. Given raw_company_name and up to 5 "
    "registry candidates (company_id, legal_name, jurisdiction), select the single matching "
    "company_id or null if none match with confidence. Return ONLY a valid MatchDecision."
)


@dataclass(slots=True)
class _Resolution:
    matched_company_id: int | None
    match_method: MatchMethod | None
    match_score: Decimal | None
    quarantine_reason: ReasonCode | None
    quarantine_detail: str | None


def normalize_entity_name(name: str) -> str:
    """Normalize an entity name by folding unicode, punctuation, and legal suffixes."""
    folded = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", name))
    ascii_ish = "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")
    lowered = ascii_ish.casefold()
    no_dots = _DOTTED_ABBREV_RE.sub(lambda m: m.group(0).replace(".", ""), lowered)
    with_and = no_dots.replace("&", " and ")
    cleaned = _NON_ALNUM_RE.sub(" ", with_and)
    tokens = _MULTI_SPACE_RE.sub(" ", cleaned).strip().split()
    while len(tokens) > 1 and tokens[-1] in _LEGAL_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def fetch_registry_entries(conn: psycopg.Connection[Any]) -> list[RegistryEntry]:
    """Load read-only reference entities from registry_sync.companies."""
    rows = conn.execute(
        """
        SELECT id, legal_name, COALESCE(normalized_name, ''), jurisdiction
        FROM registry_sync.companies
        ORDER BY id
        """
    ).fetchall()
    if not conn.autocommit:
        conn.commit()
    return [
        RegistryEntry(
            company_id=int(row[0]),
            legal_name=str(row[1]),
            normalized_name=str(row[2]),
            jurisdiction=str(row[3]),
        )
        for row in rows
    ]


def _build_norm_index(
    entries: list[RegistryEntry],
) -> tuple[dict[str, list[RegistryEntry]], list[tuple[RegistryEntry, tuple[str, ...]]]]:
    exact_index: dict[str, list[RegistryEntry]] = {}
    searchable: list[tuple[RegistryEntry, tuple[str, ...]]] = []

    for entry in entries:
        variants: list[str] = []
        legal_norm = normalize_entity_name(entry.legal_name)
        if legal_norm:
            variants.append(legal_norm)
        stored_norm = normalize_entity_name(entry.normalized_name) if entry.normalized_name else ""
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
    scored.sort(key=lambda item: (-item[0], item[1].company_id))
    return scored


def _resolve_with_llm(
    *,
    raw_company_name: str,
    candidates: list[CandidateEntity],
    settings: CleanReconcileSettings,
    run_id: UUID,
    idempotency_key: str,
) -> tuple[_Resolution, int, Decimal]:
    allowed_ids = {cand.company_id for cand in candidates}
    prompt_payload = {
        "raw_company_name": raw_company_name,
        "candidates": [cand.model_dump() for cand in candidates],
    }
    request = LLMRequest[MatchDecision](
        provider=settings.llm_provider,
        model=settings.llm_model,
        messages=[
            Message(role="system", content=_TIE_BREAKER_SYSTEM_PROMPT),
            Message(role="user", content=json.dumps(prompt_payload, ensure_ascii=False)),
        ],
        response_schema=MatchDecision,
        temperature=0.0,
        max_tokens=256,
        caller_service="clean-reconcile",
        run_id=run_id,
        idempotency_key=idempotency_key,
    )
    try:
        response = call_structured(request)
    except AdapterError as exc:
        return (
            _Resolution(
                matched_company_id=None,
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
    selected_id = decision.selected_company_id
    if selected_id is None:
        return (
            _Resolution(
                matched_company_id=None,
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
                matched_company_id=None,
                match_method=None,
                match_score=None,
                quarantine_reason="AMBIGUOUS_MATCH_UNRESOLVED",
                quarantine_detail=(
                    f"LLM returned company_id {selected_id} outside supplied candidates "
                    f"{sorted(allowed_ids)}"
                ),
            ),
            1,
            cost,
        )

    clamped_score = min(max(decision.confidence * 100.0, 0.0), 100.0)
    return (
        _Resolution(
            matched_company_id=selected_id,
            match_method="llm",
            match_score=Decimal(f"{clamped_score:.2f}"),
            quarantine_reason=None,
            quarantine_detail=None,
        ),
        1,
        cost,
    )


def _match_single_name(
    *,
    raw_company_name: str,
    exact_index: dict[str, list[RegistryEntry]],
    searchable: list[tuple[RegistryEntry, tuple[str, ...]]],
    settings: CleanReconcileSettings,
    run_id: UUID,
    idempotency_key: str,
) -> tuple[_Resolution, int, Decimal]:
    if not searchable:
        return (
            _Resolution(
                matched_company_id=None,
                match_method=None,
                match_score=None,
                quarantine_reason="NO_REGISTRY_MATCH",
                quarantine_detail="Reference registry has zero companies",
            ),
            0,
            Decimal("0"),
        )

    query_norm = normalize_entity_name(raw_company_name)
    if not query_norm:
        return (
            _Resolution(
                matched_company_id=None,
                match_method=None,
                match_score=None,
                quarantine_reason="NO_REGISTRY_MATCH",
                quarantine_detail=f"Entity name {raw_company_name!r} normalized to empty string",
            ),
            0,
            Decimal("0"),
        )

    exact_matches = exact_index.get(query_norm, [])
    if len(exact_matches) == 1:
        return (
            _Resolution(
                matched_company_id=exact_matches[0].company_id,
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
                company_id=entry.company_id,
                legal_name=entry.legal_name,
                jurisdiction=entry.jurisdiction,
            )
            for entry in exact_matches[:_MAX_CANDIDATES]
        ]
        return _resolve_with_llm(
            raw_company_name=raw_company_name,
            candidates=candidates,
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
                matched_company_id=None,
                match_method=None,
                match_score=None,
                quarantine_reason="NO_REGISTRY_MATCH",
                quarantine_detail=(
                    f"Best RapidFuzz score {top1_score:.2f} below threshold {_LLM_BAND_LOW:.0f} "
                    f"for {raw_company_name!r}"
                ),
            ),
            0,
            Decimal("0"),
        )

    if top1_score >= _AUTO_MATCH_THRESHOLD and margin >= _MIN_MARGIN:
        return (
            _Resolution(
                matched_company_id=top1_entry.company_id,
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
            company_id=entry.company_id,
            legal_name=entry.legal_name,
            jurisdiction=entry.jurisdiction,
        )
        for _score, entry in scored[:_MAX_CANDIDATES]
    ]
    return _resolve_with_llm(
        raw_company_name=raw_company_name,
        candidates=candidates,
        settings=settings,
        run_id=run_id,
        idempotency_key=idempotency_key,
    )


def reconcile_rows(
    validated_rows: list[ValidatedRow],
    registry_entries: list[RegistryEntry],
    *,
    batch_id: UUID,
    run_id: UUID,
    settings: CleanReconcileSettings,
) -> MatchOutcome:
    """Reconcile validated rows against registry entries with exact, RapidFuzz, and LLM."""
    exact_index, searchable = _build_norm_index(registry_entries)
    cache: dict[str, _Resolution] = {}
    loaded: list[LoadedRecord] = []
    quarantined: list[QuarantinedRow] = []
    counts: dict[MatchMethod, int] = {"exact": 0, "rapidfuzz": 0, "llm": 0}
    llm_calls = 0
    llm_cost_usd = Decimal("0")

    for row in validated_rows:
        resolution = cache.get(row.raw_company_name)
        if resolution is None:
            resolution, calls_delta, cost_delta = _match_single_name(
                raw_company_name=row.raw_company_name,
                exact_index=exact_index,
                searchable=searchable,
                settings=settings,
                run_id=run_id,
                idempotency_key=f"{batch_id}:{row.source_row_num}",
            )
            cache[row.raw_company_name] = resolution
            llm_calls += calls_delta
            llm_cost_usd += cost_delta

        if (
            resolution.matched_company_id is None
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
                raw_company_name=row.raw_company_name,
                matched_company_id=resolution.matched_company_id,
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
