import hashlib
import os
import stat
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import structlog
from pydantic import BaseModel

from core_verify import (
    DEFAULT_HTML_PAGE_MAX_CHARS,
    DocumentParseError,
    DocumentPeriod,
    ParsedDocument,
    ReasonCode,
    RejectedField,
    VerifiedField,
    document_period,
    judge_citation,
    parse_document,
    verify_extraction_with_scale_guard,
)
from core_verify.models import ParsedPage
from core_verify.parser import MAX_HTML_BYTES, MAX_PDF_BYTES
from extract.chunking import (
    ChunkResult,
    estimate_document_chars,
    merge_chunk_results,
    plan_chunks,
)
from extract.config import ExtractSettings
from extract.doc_types import DocTypeSpec, default_output_to_candidates, get_doc_type
from extract.doc_types.base import FieldSpec
from extract.errors import DocumentIntegrityError, ExtractionBudgetError
from extract.metadata import metadata_fields
from extract.models import (
    DocumentExtractionOutcome,
    DocumentInput,
    DocumentPageRecord,
    ReviewQueueItem,
    reason_priority,
)
from extract.page_select import PageScore, select_pages
from extract.prompts import MAX_BATCH_REQUESTS, MAX_BATCH_TEXT_CHARS, build_extraction_batches
from llm_adapter import (
    AdapterError,
    LLMRequest,
    ProviderHTTPError,
    ProviderRefusalError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
    SchemaValidationError,
    TruncatedOutputError,
    call_structured,
)
from llm_adapter.config import ProviderName
from sourcetrace_platform.config import collect_secret_values
from sourcetrace_platform.logging import redact_secrets
from sourcetrace_platform.runs import RunStatus

_TEXT_PREVIEW_LEN = 500
_MAX_ERROR_DETAIL_LEN = 2000


@dataclass(frozen=True, slots=True)
class _ErrorRoute:
    reason_code: ReasonCode
    doc_status: RunStatus
    log_event: str
    is_error: bool


_ERROR_ROUTES: dict[type[AdapterError], _ErrorRoute] = {
    ProviderRefusalError: _ErrorRoute(
        reason_code=ReasonCode.LLM_REFUSED,
        doc_status="partial",
        log_event="extract_provider_refusal",
        is_error=False,
    ),
    SchemaValidationError: _ErrorRoute(
        reason_code=ReasonCode.SCHEMA_INVALID,
        doc_status="partial",
        log_event="extract_schema_validation_failed",
        is_error=False,
    ),
    RateLimitError: _ErrorRoute(
        reason_code=ReasonCode.LLM_ERROR,
        doc_status="failed",
        log_event="extract_provider_error",
        is_error=True,
    ),
    ProviderTimeoutError: _ErrorRoute(
        reason_code=ReasonCode.LLM_ERROR,
        doc_status="failed",
        log_event="extract_provider_error",
        is_error=True,
    ),
    ProviderHTTPError: _ErrorRoute(
        reason_code=ReasonCode.LLM_ERROR,
        doc_status="failed",
        log_event="extract_provider_error",
        is_error=True,
    ),
    ProviderUnavailableError: _ErrorRoute(
        reason_code=ReasonCode.LLM_ERROR,
        doc_status="failed",
        log_event="extract_provider_unavailable",
        is_error=True,
    ),
    TruncatedOutputError: _ErrorRoute(
        reason_code=ReasonCode.SCHEMA_INVALID,
        doc_status="partial",
        log_event="extract_output_truncated",
        is_error=False,
    ),
}
_HANDLED_PROVIDER_ERRORS = tuple(_ERROR_ROUTES)

_logger = structlog.get_logger("extract.engine")


def _relative_image_path(image_path: str | None, data_dir: Path) -> str:
    if not image_path:
        return ""
    resolved_data = data_dir.resolve()
    resolved_img = Path(image_path).resolve()
    if resolved_img.is_relative_to(resolved_data):
        return resolved_img.relative_to(resolved_data).as_posix()
    return image_path


def _build_page_records(parsed_doc: ParsedDocument, data_dir: Path) -> list[DocumentPageRecord]:
    return [
        DocumentPageRecord(
            doc_id=parsed_doc.doc_id,
            page_num=page.page_num,
            width_pt=page.width_pt,
            height_pt=page.height_pt,
            rotation_applied=page.rotation_applied,
            ocr_used=page.ocr_used,
            ocr_confidence=page.ocr_confidence,
            page_text_preview=page.text[:_TEXT_PREVIEW_LEN],
            tokens_sha256=page.tokens_sha256,
            image_path=_relative_image_path(page.image_path, data_dir),
        )
        for page in parsed_doc.pages
    ]


def _reject_all_fields(
    spec: DocTypeSpec,
    *,
    reason_code: ReasonCode,
    reason_detail: str,
) -> list[RejectedField]:
    return [
        RejectedField(
            field_path=field_spec.field_path,
            proposed_value=None,
            proposed_citation=None,
            reason_code=reason_code,
            reason_detail=reason_detail,
        )
        for field_spec in spec.fields
    ]


def _to_review_items(
    doc_id: str,
    schema_version: str,
    rejected_fields: list[RejectedField],
) -> list[ReviewQueueItem]:
    items = [
        ReviewQueueItem(
            doc_id=doc_id,
            schema_version=schema_version,
            field_path=rejected.field_path,
            proposed_value=rejected.proposed_value,
            proposed_citation=rejected.proposed_citation,
            reason_code=rejected.reason_code,
            reason_detail=rejected.reason_detail[:_MAX_ERROR_DETAIL_LEN],
            priority=reason_priority(rejected.reason_code),
        )
        for rejected in rejected_fields
    ]
    items.sort(key=lambda item: (item.priority, item.field_path))
    return items


def _reconcile_outcome_fields(
    verified_fields: list[VerifiedField],
    rejected_fields: list[RejectedField],
) -> tuple[list[VerifiedField], list[RejectedField]]:
    rejected_by_path: dict[str, RejectedField] = {}
    for rej in rejected_fields:
        existing = rejected_by_path.get(rej.field_path)
        if existing is None or reason_priority(rej.reason_code) < reason_priority(
            existing.reason_code
        ):
            rejected_by_path[rej.field_path] = rej

    verified_counts = Counter(vf.field_path for vf in verified_fields)
    dedup_verified: list[VerifiedField] = []
    for vf in verified_fields:
        if vf.field_path in rejected_by_path:
            continue
        if verified_counts[vf.field_path] > 1:
            rejected_by_path[vf.field_path] = RejectedField(
                field_path=vf.field_path,
                proposed_value=None,
                proposed_citation=None,
                reason_code=ReasonCode.SCHEMA_INVALID,
                reason_detail=f"Duplicate verified field_path {vf.field_path!r}",
            )
            continue
        dedup_verified.append(vf)

    return dedup_verified, list(rejected_by_path.values())


def _handle_provider_error(
    exc: AdapterError,
    *,
    doc: DocumentInput,
    doc_type_spec: DocTypeSpec,
    provider: ProviderName,
    model: str,
    extra_secrets: tuple[str, ...],
) -> tuple[int, int, str, list[RejectedField], RunStatus]:
    route = next(cfg for err_cls, cfg in _ERROR_ROUTES.items() if isinstance(exc, err_cls))
    token_input = exc.input_tokens or 0
    token_output = exc.output_tokens or 0
    error_detail = redact_secrets(
        str(exc),
        extra_secrets=extra_secrets,
    )[:_MAX_ERROR_DETAIL_LEN]
    rejected_fields = _reject_all_fields(
        doc_type_spec,
        reason_code=route.reason_code,
        reason_detail=error_detail,
    )
    log_fn = _logger.error if route.is_error else _logger.warning
    log_fn(
        route.log_event,
        doc_id=doc.doc_id,
        doc_type=doc.doc_type,
        provider=provider,
        model=model,
        error=error_detail,
    )
    return token_input, token_output, error_detail, rejected_fields, route.doc_status


def parse_verified_document(
    file_path: Path,
    doc_id: str,
    *,
    render_png_dir: Path,
    cache_dir: Path,
    html_page_max_chars: int = DEFAULT_HTML_PAGE_MAX_CHARS,
    expected_sha256: str | None = None,
) -> ParsedDocument:
    """Hash and parse the same private snapshot of a document.

    The snapshot must hash to ``expected_sha256`` (the recorded hash of a restored file), or to
    ``doc_id`` when none is given.
    """
    with tempfile.TemporaryDirectory(prefix="extract_document_") as tmp_dir:
        snapshot = Path(tmp_dir) / ("document" + file_path.suffix)
        digest = hashlib.sha256()
        fd = os.open(file_path, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as source, snapshot.open("wb") as target:
            source_stat = os.fstat(source.fileno())
            if not stat.S_ISREG(source_stat.st_mode):
                raise DocumentParseError("Document source must be a regular file")
            head = source.read(512)
            if head.startswith(b"%PDF-"):
                limit = MAX_PDF_BYTES
            elif file_path.suffix.lower() != ".pdf" and (
                file_path.suffix.lower() in (".html", ".htm")
                or head.lstrip()
                .lower()
                .startswith((b"<!doctype html", b"<html", b"<head", b"<body"))
            ):
                limit = MAX_HTML_BYTES
            else:
                raise DocumentParseError("Unsupported document format")
            if source_stat.st_size > limit:
                raise DocumentParseError("Document exceeds byte limit")
            total = len(head)
            if total > limit:
                raise DocumentParseError("Document exceeds byte limit")
            digest.update(head)
            target.write(head)
            while block := source.read(min(1024 * 1024, limit - total + 1)):
                total += len(block)
                if total > limit:
                    raise DocumentParseError("Document exceeds byte limit")
                digest.update(block)
                target.write(block)
        if digest.hexdigest() != (expected_sha256 or doc_id):
            raise DocumentIntegrityError("Document content does not match doc_id")
        parsed_doc = parse_document(
            snapshot,
            doc_id,
            render_png_dir=render_png_dir,
            cache_dir=cache_dir,
            html_page_max_chars=html_page_max_chars,
        )
    return parsed_doc


@dataclass(slots=True)
class _ExtractionResult:
    verified_fields: list[VerifiedField]
    rejected_fields: list[RejectedField]
    doc_status: RunStatus
    token_input: int = 0
    token_output: int = 0
    cost_usd: Decimal = Decimal("0")
    error_detail: str | None = None
    provider_unavailable: bool = False


def _verified_from_answered_batches(
    batch_verified: list[VerifiedField],
) -> tuple[list[VerifiedField], list[RejectedField]]:
    """Keep verified fields from batches that were answered before a later batch failed.

    A path verified identically more than once collapses to one field; differing values are
    left for review rather than guessed.
    """
    by_path: dict[str, list[VerifiedField]] = {}
    for field in batch_verified:
        by_path.setdefault(field.field_path, []).append(field)
    kept: list[VerifiedField] = []
    conflicts: list[RejectedField] = []
    for path, fields in by_path.items():
        first = fields[0]
        if all(
            (f.value_normalized, f.value_type, f.currency, f.scale_factor)
            == (first.value_normalized, first.value_type, first.currency, first.scale_factor)
            for f in fields[1:]
        ):
            kept.append(first)
        else:
            conflicts.append(
                RejectedField(
                    field_path=path,
                    reason_code=ReasonCode.SCHEMA_INVALID,
                    reason_detail="Ambiguous verified values across document parts",
                )
            )
    return kept, conflicts


def record_period(doc: DocumentInput) -> tuple[date | None, str | None]:
    """Period end and form type of the stored record, handed to the period guard.

    Extraction and revalidation both call this, so that a stored value is judged against the
    same period record that admitted it."""
    meta = doc.metadata
    return (None, None) if meta is None else (meta.period_of_report, meta.form_type)


def _substantive_rejections(
    batch_rejected: list[RejectedField], answered_paths: set[str]
) -> list[RejectedField]:
    """Rejections that carry a verdict, as opposed to a refusal or a plain missing-field note.

    A refusal or "Missing required field" note for a field another part of the document
    answered is noise; everything else (a value that failed verification) stays so that the
    field is reviewed instead of silently taking the other part's value.
    """
    kept = [
        r
        for r in batch_rejected
        if r.field_path not in answered_paths
        or (
            r.reason_code != ReasonCode.LLM_REFUSED
            and not r.reason_detail.startswith("Missing required field ")
        )
    ]
    substantive = {
        r.field_path for r in kept if not r.reason_detail.startswith("Missing required field ")
    }
    return [
        r
        for r in kept
        if r.field_path not in substantive
        or not r.reason_detail.startswith("Missing required field ")
    ]


def _select_by_period(
    fields: list[VerifiedField],
    pages: dict[int, ParsedPage],
    period: DocumentPeriod,
) -> VerifiedField | None:
    """Pick one of several verified, disagreeing values by how firmly each is pinned.

    Every candidate has passed the period guard. Among them the one whose cited cell names the
    report period by a full date, in the table's total column, outranks the others; a tie
    between different values is not resolved, and nothing here asks a model.
    """
    if not period.known:
        return None
    ranked: list[tuple[tuple[int, int], VerifiedField]] = []
    for field in fields:
        page = pages.get(field.page_num)
        if page is None:
            return None
        judgement = judge_citation(page, field.token_ids, period)
        if judgement.problem is not None:
            return None
        ranked.append((judgement.rank.key(), field))
    best = max(rank for rank, _field in ranked)
    top = sorted(
        (field for rank, field in ranked if rank == best),
        key=lambda f: (f.page_num, f.token_ids),
    )
    if any(_value_identity(f) != _value_identity(top[0]) for f in top[1:]):
        return None
    return top[0]


def _value_identity(field: VerifiedField) -> tuple[object, ...]:
    return (field.value_normalized, field.value_type, field.currency, field.scale_factor)


def _extract_whole_document(
    doc: DocumentInput,
    *,
    run_id: UUID,
    settings: ExtractSettings,
    doc_type_spec: DocTypeSpec,
    parsed_doc: ParsedDocument,
    resolved_provider: ProviderName,
    resolved_model: str,
) -> _ExtractionResult:
    batches = build_extraction_batches(
        parsed_doc,
        doc_type_spec,
        locale_hint=doc.locale_hint,
        max_page_chars=settings.extract_max_page_chars,
        include_page_images=settings.extract_include_page_images,
    )

    llm_settings = settings.to_llm_adapter_settings()
    verified_fields: list[VerifiedField] = []
    rejected_fields: list[RejectedField] = []
    token_input = 0
    token_output = 0
    cost_usd = Decimal("0")
    error_detail: str | None = None
    doc_status: RunStatus
    extra_secrets = collect_secret_values(settings)

    batch_verified: list[VerifiedField] = []
    batch_rejected: list[RejectedField] = []
    pages = {page.page_num: page for page in parsed_doc.pages}
    record_end, record_form = record_period(doc)
    doc_period = document_period(parsed_doc, period_end=record_end, form_type=record_form)
    period_paths_all = _period_paths(doc_type_spec)
    provider_unavailable = False
    for index, messages in enumerate(batches):
        key = f"{run_id}:{doc.doc_id}:{doc_type_spec.schema_version}"
        if len(batches) > 1:
            evidence_hash = hashlib.sha256(messages[1].content.encode("utf-8")).hexdigest()
            key += f":part:{index + 1}:{len(batches)}:{evidence_hash}"
        request: LLMRequest[BaseModel] = LLMRequest(
            provider=resolved_provider,
            model=resolved_model,
            messages=messages,
            response_schema=doc_type_spec.response_schema,
            temperature=settings.extract_temperature,
            max_tokens=settings.extract_max_tokens,
            timeout_s=settings.extract_timeout_s,
            max_retries=settings.extract_max_retries,
            caller_service="extract",
            run_id=run_id,
            idempotency_key=key,
        )
        try:
            llm_response = call_structured(request, settings=llm_settings)
        except _HANDLED_PROVIDER_ERRORS as exc:
            failed_input, failed_output, error_detail, rejected_fields, doc_status = (
                _handle_provider_error(
                    exc,
                    doc=doc,
                    doc_type_spec=doc_type_spec,
                    provider=resolved_provider,
                    model=resolved_model,
                    extra_secrets=extra_secrets,
                )
            )
            token_input += failed_input
            token_output += failed_output
            provider_unavailable = isinstance(exc, ProviderUnavailableError)
            # Fields verified by earlier answered batches survive the failure of a later one.
            kept, kept_conflicts = _verified_from_answered_batches(batch_verified)
            answered = {f.field_path for f in kept} | {c.field_path for c in kept_conflicts}
            # A value an answered batch proposed and the checks refused still counts against
            # the field, as it does when every batch answers.
            earlier = _substantive_rejections(batch_rejected, answered)
            verified_fields, rejected_fields = _reconcile_outcome_fields(
                kept,
                [
                    *kept_conflicts,
                    *earlier,
                    *(r for r in rejected_fields if r.field_path not in answered),
                ],
            )
            if verified_fields:
                doc_status = "partial"
            break
        token_input += llm_response.usage.input_tokens
        token_output += llm_response.usage.output_tokens
        cost_usd += llm_response.usage.estimated_cost_usd
        candidates, schema_rejected = default_output_to_candidates(
            llm_response.parsed,
            doc_type_spec,
        )
        scale_paths = frozenset(
            field.field_path for field in doc_type_spec.fields if field.supports_scale
        )
        report = verify_extraction_with_scale_guard(
            parsed_doc,
            candidates,
            locale_hint=doc.locale_hint,
            scale_field_paths=scale_paths,
            period_field_paths=_period_paths(doc_type_spec),
            total_field_paths=_total_paths(doc_type_spec),
            field_labels=doc_type_spec.field_labels(),
            document_period_end=record_end,
            document_form_type=record_form,
        )
        verified, rejected = _reconcile_outcome_fields(
            report.verified,
            [*schema_rejected, *report.rejected],
        )
        batch_verified.extend(verified)
        batch_rejected.extend(rejected)
    else:
        by_path: dict[str, list[VerifiedField]] = {}
        for field in batch_verified:
            by_path.setdefault(field.field_path, []).append(field)
        conflicts: list[RejectedField] = []
        for path, fields in by_path.items():
            unique_fields: list[VerifiedField] = []
            for field in fields:
                if not any(
                    f.page_num == field.page_num
                    and f.token_ids == field.token_ids
                    and f.value_normalized == field.value_normalized
                    and f.scale_factor == field.scale_factor
                    for f in unique_fields
                ):
                    unique_fields.append(field)
            fields = unique_fields
            first = fields[0]
            identity = (
                first.value_normalized,
                first.value_type,
                first.currency,
                first.scale_factor,
            )
            if any(
                (f.value_normalized, f.value_type, f.currency, f.scale_factor) != identity
                for f in fields[1:]
            ):
                # Disagreeing verified values are settled by the period each one cites, never by
                # asking a model; what that cannot settle goes to review.
                selected = (
                    _select_by_period(fields, pages, doc_period)
                    if path in period_paths_all
                    else None
                )
                if selected is not None:
                    verified_fields.append(selected)
                else:
                    conflicts.append(
                        RejectedField(
                            field_path=path,
                            reason_code=ReasonCode.SCHEMA_INVALID,
                            reason_detail="Ambiguous verified values across document parts",
                        )
                    )
            else:
                verified_fields.append(first)
        rejected_fields = _substantive_rejections(batch_rejected, set(by_path))
        verified_fields, rejected_fields = _reconcile_outcome_fields(
            verified_fields,
            [*rejected_fields, *conflicts],
        )
        doc_status = "completed" if verified_fields and not rejected_fields else "partial"
    return _ExtractionResult(
        verified_fields=verified_fields,
        rejected_fields=rejected_fields,
        doc_status=doc_status,
        token_input=token_input,
        token_output=token_output,
        cost_usd=cost_usd,
        error_detail=error_detail,
        provider_unavailable=provider_unavailable,
    )


def _total_paths(doc_type_spec: DocTypeSpec) -> frozenset[str]:
    """Fields that must be a consolidated total, never one segment's figure."""
    return frozenset(f.field_path for f in doc_type_spec.fields if f.consolidated_total)


def _period_paths(doc_type_spec: DocTypeSpec) -> frozenset[str]:
    """Fields read from period-by-period tables, which must cite the latest period column."""
    return frozenset(f.field_path for f in doc_type_spec.fields if f.latest_period_only)


def _should_chunk(
    parsed_doc: ParsedDocument,
    doc_type_spec: DocTypeSpec,
    settings: ExtractSettings,
) -> bool:
    """Small documents keep the single-request path; large ones are selected and chunked."""
    del doc_type_spec
    if not settings.extract_chunking_enabled:
        return False
    return (
        parsed_doc.page_count > settings.extract_max_pages_selected
        or estimate_document_chars(parsed_doc) > settings.extract_chunk_max_chars
    )


def _drop_unrequested_rejections(
    rejected: list[RejectedField],
    *,
    requested: frozenset[str],
    known: frozenset[str],
) -> list[RejectedField]:
    """Ignore rejections for fields that were already resolved and not asked for again."""
    return [r for r in rejected if r.field_path in requested or r.field_path not in known]


def _apply_score_cutoff(selected: list[PageScore], cutoff: float) -> list[PageScore]:
    """Drop selected pages scoring below ``cutoff`` times the best page's score."""
    if not selected or cutoff <= 0:
        return selected
    top = max(item.score for item in selected)
    kept = [item for item in selected if item.score >= cutoff * top]
    return kept or selected[:1]


def _fields_for_chunk(
    unresolved: list[FieldSpec], position: int, optional_chunks: int
) -> list[FieldSpec]:
    """Required fields are chased through every chunk; optional ones only in the first few."""
    if position < optional_chunks:
        return unresolved
    return [f for f in unresolved if f.required]


def _extract_in_chunks(
    doc: DocumentInput,
    *,
    run_id: UUID,
    settings: ExtractSettings,
    doc_type_spec: DocTypeSpec,
    parsed_doc: ParsedDocument,
    resolved_provider: ProviderName,
    resolved_model: str,
) -> _ExtractionResult:
    """Select relevant pages, then ask only for still-unresolved fields, chunk by chunk."""
    selected = _apply_score_cutoff(
        select_pages(parsed_doc, doc_type_spec, max_pages=settings.extract_max_pages_selected),
        settings.extract_page_score_cutoff,
    )
    chunks = plan_chunks(
        parsed_doc,
        selected,
        max_chars=settings.extract_chunk_max_chars,
        max_pages=settings.extract_chunk_max_pages,
    )
    llm_settings = settings.to_llm_adapter_settings()
    extra_secrets = collect_secret_values(settings)
    known_paths = frozenset(f.field_path for f in doc_type_spec.fields)
    scale_paths = frozenset(f.field_path for f in doc_type_spec.fields if f.supports_scale)
    record_end, record_form = record_period(doc)
    unresolved = list(doc_type_spec.fields)
    results: list[ChunkResult] = []
    token_input = 0
    token_output = 0
    cost_usd = Decimal("0")
    error_detail: str | None = None
    requests_made = 0
    total_chars = 0
    failed_chunks = 0
    answered_chunks = 0
    provider_unavailable = False

    for position, chunk in enumerate(chunks):
        asked = _fields_for_chunk(unresolved, position, settings.extract_optional_field_chunks)
        if not asked:
            break
        restricted = replace(doc_type_spec, fields=tuple(asked))
        requested = frozenset(f.field_path for f in asked)
        batches = build_extraction_batches(
            parsed_doc,
            restricted,
            locale_hint=doc.locale_hint,
            max_page_chars=settings.extract_chunk_max_chars,
            include_page_images=settings.extract_include_page_images,
            page_nums=chunk.page_nums,
        )
        for part, messages in enumerate(batches, start=1):
            requests_made += 1
            total_chars += sum(len(m.content) for m in messages)
            if requests_made > MAX_BATCH_REQUESTS or total_chars > MAX_BATCH_TEXT_CHARS:
                raise ExtractionBudgetError("Document exceeds extraction request budget")
            evidence_hash = hashlib.sha256(
                (",".join(sorted(requested)) + "\n" + messages[1].content).encode("utf-8")
            ).hexdigest()
            request: LLMRequest[BaseModel] = LLMRequest(
                provider=resolved_provider,
                model=resolved_model,
                messages=messages,
                response_schema=doc_type_spec.response_schema,
                temperature=settings.extract_temperature,
                max_tokens=settings.extract_max_tokens,
                timeout_s=settings.extract_timeout_s,
                max_retries=settings.extract_max_retries,
                caller_service="extract",
                run_id=run_id,
                idempotency_key=(
                    f"{run_id}:{doc.doc_id}:{doc_type_spec.schema_version}:chunk:"
                    f"{chunk.index}.{part}:{evidence_hash}"
                ),
            )
            try:
                llm_response = call_structured(request, settings=llm_settings)
            except _HANDLED_PROVIDER_ERRORS as exc:
                route = next(cfg for cls, cfg in _ERROR_ROUTES.items() if isinstance(exc, cls))
                failed_input, failed_output, detail, failed_fields, _failed_status = (
                    _handle_provider_error(
                        exc,
                        doc=doc,
                        doc_type_spec=doc_type_spec,
                        provider=resolved_provider,
                        model=resolved_model,
                        extra_secrets=extra_secrets,
                    )
                )
                token_input += failed_input
                token_output += failed_output
                error_detail = error_detail or detail
                if route.is_error:
                    failed_chunks += 1
                results.append(
                    ChunkResult(
                        chunk_index=chunk.index,
                        verified=(),
                        rejected=tuple(r for r in failed_fields if r.field_path in requested),
                    )
                )
                if isinstance(exc, ProviderUnavailableError):
                    provider_unavailable = True
                    break
                continue
            answered_chunks += 1
            token_input += llm_response.usage.input_tokens
            token_output += llm_response.usage.output_tokens
            cost_usd += llm_response.usage.estimated_cost_usd
            candidates, schema_rejected = default_output_to_candidates(
                llm_response.parsed, restricted
            )
            report = verify_extraction_with_scale_guard(
                parsed_doc,
                candidates,
                locale_hint=doc.locale_hint,
                scale_field_paths=scale_paths,
                period_field_paths=_period_paths(doc_type_spec),
                total_field_paths=_total_paths(doc_type_spec),
                field_labels=doc_type_spec.field_labels(),
                document_period_end=record_end,
                document_form_type=record_form,
            )
            verified, rejected = _reconcile_outcome_fields(
                report.verified, [*schema_rejected, *report.rejected]
            )
            results.append(
                ChunkResult(
                    chunk_index=chunk.index,
                    verified=tuple(verified),
                    rejected=tuple(
                        _drop_unrequested_rejections(
                            rejected, requested=requested, known=known_paths
                        )
                    ),
                )
            )
        if provider_unavailable:
            break
        resolved = {v.field_path for r in results for v in r.verified}
        unresolved = [f for f in doc_type_spec.fields if f.field_path not in resolved]

    if failed_chunks and not answered_chunks:
        return _ExtractionResult(
            verified_fields=[],
            rejected_fields=_reject_all_fields(
                doc_type_spec,
                reason_code=ReasonCode.LLM_ERROR,
                reason_detail=error_detail or "Provider error on every chunk",
            ),
            doc_status="failed",
            token_input=token_input,
            token_output=token_output,
            cost_usd=cost_usd,
            error_detail=error_detail,
            provider_unavailable=provider_unavailable,
        )
    if failed_chunks:
        _logger.warning(
            "extract_chunks_failed",
            doc_id=doc.doc_id,
            failed_chunks=failed_chunks,
            answered_chunks=answered_chunks,
        )

    verified_fields, rejected_fields = merge_chunk_results(results)
    seen = {f.field_path for f in verified_fields} | {f.field_path for f in rejected_fields}
    for field_spec in doc_type_spec.fields:
        if field_spec.required and field_spec.field_path not in seen:
            rejected_fields.append(
                RejectedField(
                    field_path=field_spec.field_path,
                    proposed_value=None,
                    proposed_citation=None,
                    reason_code=(
                        ReasonCode.LLM_ERROR if provider_unavailable else ReasonCode.SCHEMA_INVALID
                    ),
                    reason_detail=(
                        "Provider unavailable; remaining chunks were skipped"
                        if provider_unavailable
                        else f"Missing required field {field_spec.field_path!r} in selected pages"
                    ),
                )
            )
    verified_fields, rejected_fields = _reconcile_outcome_fields(verified_fields, rejected_fields)
    return _ExtractionResult(
        verified_fields=verified_fields,
        rejected_fields=rejected_fields,
        doc_status="completed" if verified_fields and not rejected_fields else "partial",
        token_input=token_input,
        token_output=token_output,
        cost_usd=cost_usd,
        error_detail=error_detail,
        provider_unavailable=provider_unavailable,
    )


def extract_document(
    doc: DocumentInput,
    *,
    run_id: UUID,
    settings: ExtractSettings,
    provider: ProviderName | None = None,
    model: str | None = None,
) -> DocumentExtractionOutcome:
    """Parse, prompt via llm-adapter, and deterministically verify a single document."""
    doc_type_spec = get_doc_type(doc.doc_type)
    if len(doc_type_spec.fields) > 64:
        raise ExtractionBudgetError("Document type exceeds extraction field budget")
    resolved_provider = provider or settings.extract_provider
    resolved_model = model or settings.extract_model
    extractor_id = f"{resolved_provider}:{resolved_model}"
    doc_run_id = uuid4()
    started_at = datetime.now(UTC)
    start_mono = time.monotonic()

    parsed_doc = parse_verified_document(
        doc.file_path,
        doc.doc_id,
        render_png_dir=settings.artifacts_pages_dir(),
        cache_dir=settings.pages_cache_dir(),
        html_page_max_chars=settings.extract_html_page_max_chars,
        expected_sha256=doc.expected_file_sha256,
    )
    page_records = _build_page_records(parsed_doc, settings.data_dir)
    ocr_pages = sum(1 for page in parsed_doc.pages if page.ocr_used)

    # Fields the stored filing record already answers are not asked from the model.
    from_metadata, model_fields = metadata_fields(doc_type_spec, doc.metadata)
    if from_metadata:
        doc_type_spec = replace(doc_type_spec, fields=model_fields)

    if from_metadata and not model_fields:
        result = _ExtractionResult(verified_fields=[], rejected_fields=[], doc_status="completed")
    elif _should_chunk(parsed_doc, doc_type_spec, settings):
        result = _extract_in_chunks(
            doc,
            run_id=run_id,
            settings=settings,
            doc_type_spec=doc_type_spec,
            parsed_doc=parsed_doc,
            resolved_provider=resolved_provider,
            resolved_model=resolved_model,
        )
    else:
        result = _extract_whole_document(
            doc,
            run_id=run_id,
            settings=settings,
            doc_type_spec=doc_type_spec,
            parsed_doc=parsed_doc,
            resolved_provider=resolved_provider,
            resolved_model=resolved_model,
        )
    if from_metadata:
        known = {f.field_path for f in from_metadata}
        result = replace(
            result,
            verified_fields=[*from_metadata, *result.verified_fields],
            rejected_fields=[r for r in result.rejected_fields if r.field_path not in known],
            doc_status="partial" if result.doc_status == "failed" else result.doc_status,
        )
    verified_fields = result.verified_fields
    rejected_fields = result.rejected_fields
    doc_status = result.doc_status
    token_input = result.token_input
    token_output = result.token_output
    cost_usd = result.cost_usd
    error_detail = result.error_detail
    provider_unavailable = result.provider_unavailable

    finished_at = datetime.now(UTC)
    duration_ms = max(0, round((time.monotonic() - start_mono) * 1000))
    review_items = _to_review_items(
        doc.doc_id,
        doc_type_spec.schema_version,
        rejected_fields,
    )
    total_fields = len(verified_fields) + len(review_items)

    return DocumentExtractionOutcome(
        doc_id=doc.doc_id,
        doc_type=doc.doc_type,
        doc_run_id=doc_run_id,
        schema_version=doc_type_spec.schema_version,
        extractor_id=extractor_id,
        status=doc_status,
        total_fields=total_fields,
        verified_fields=verified_fields,
        rejected_fields=rejected_fields,
        review_items=review_items,
        pages=page_records,
        ocr_pages=ocr_pages,
        token_input=token_input,
        token_output=token_output,
        cost_usd=cost_usd,
        duration_ms=duration_ms,
        started_at=started_at,
        finished_at=finished_at,
        error_detail=error_detail,
        provider_unavailable=provider_unavailable,
    )
