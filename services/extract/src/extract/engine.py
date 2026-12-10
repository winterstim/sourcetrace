import hashlib
import os
import stat
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import structlog
from pydantic import BaseModel

from core_verify import (
    DocumentParseError,
    ParsedDocument,
    ReasonCode,
    RejectedField,
    VerifiedField,
    parse_document,
    verify_extraction,
)
from core_verify.parser import MAX_HTML_BYTES, MAX_PDF_BYTES
from extract.config import ExtractSettings
from extract.doc_types import DocTypeSpec, default_output_to_candidates, get_doc_type
from extract.errors import DocumentIntegrityError, ExtractionBudgetError
from extract.models import (
    DocumentExtractionOutcome,
    DocumentInput,
    DocumentPageRecord,
    ReviewQueueItem,
    reason_priority,
)
from extract.prompts import build_extraction_batches, scale_context_for_citation
from llm_adapter import (
    AdapterError,
    LLMRequest,
    ProviderHTTPError,
    ProviderRefusalError,
    ProviderTimeoutError,
    RateLimitError,
    SchemaValidationError,
    call_structured,
)
from llm_adapter.config import ProviderName
from llm_adapter.models import Message
from sourcetrace_platform.config import collect_secret_values
from sourcetrace_platform.logging import redact_secrets
from sourcetrace_platform.runs import RunStatus

_TEXT_PREVIEW_LEN = 500
_MAX_ERROR_DETAIL_LEN = 2000


class _CandidateSelection(BaseModel):
    candidate_index: int | None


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
) -> ParsedDocument:
    """Hash and parse the same private snapshot of a document."""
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
        if digest.hexdigest() != doc_id:
            raise DocumentIntegrityError("Document content does not match doc_id")
        parsed_doc = parse_document(
            snapshot,
            doc_id,
            render_png_dir=render_png_dir,
            cache_dir=cache_dir,
        )
    return parsed_doc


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
    )
    page_records = _build_page_records(parsed_doc, settings.data_dir)
    ocr_pages = sum(1 for page in parsed_doc.pages if page.ocr_used)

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
    for index, messages in enumerate(batches):
        key = f"{doc.doc_id}:{doc_type_spec.schema_version}"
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
            break
        token_input += llm_response.usage.input_tokens
        token_output += llm_response.usage.output_tokens
        cost_usd += llm_response.usage.estimated_cost_usd
        candidates, schema_rejected = default_output_to_candidates(
            llm_response.parsed,
            doc_type_spec,
        )
        pages = {page.page_num: page for page in parsed_doc.pages}
        scale_paths = {field.field_path for field in doc_type_spec.fields if field.supports_scale}
        safe_candidates = []
        for candidate in candidates:
            page = pages.get(candidate.citation.page_num) if candidate.citation else None
            context, ambiguous = (
                scale_context_for_citation(parsed_doc, page.page_num, candidate.citation.token_ids)
                if page is not None and candidate.citation is not None
                else ("", False)
            )
            scale_citation_matches = candidate.scale_citation is not None and all(
                f"[{token_id}]" in context for token_id in candidate.scale_citation.token_ids
            )
            if (
                candidate.field_path in scale_paths
                and candidate.status == "extracted"
                and (
                    ambiguous
                    or (context and (candidate.scale_factor == 1 or not scale_citation_matches))
                    or (candidate.scale_factor != 1 and not scale_citation_matches)
                )
            ):
                schema_rejected.append(
                    RejectedField(
                        field_path=candidate.field_path,
                        proposed_value=candidate.value,
                        proposed_citation=candidate.citation,
                        reason_code=ReasonCode.SCALE_UNVERIFIED,
                        reason_detail=(
                            "Scale declaration is missing, ambiguous, or outside this table"
                        ),
                    )
                )
            else:
                safe_candidates.append(candidate)
        report = verify_extraction(parsed_doc, safe_candidates, locale_hint=doc.locale_hint)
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
                # Selection is restricted to verified candidates and their cited context.
                contexts = []
                for number, field in enumerate(fields, 1):
                    page = pages[field.page_num]
                    positions = [
                        i
                        for i, token in enumerate(page.tokens)
                        if token.token_id in field.token_ids
                    ]
                    if not positions:
                        continue
                    start = max(0, min(positions) - 30)
                    end = min(len(page.tokens), max(positions) + 31)
                    context = " ".join(t.text for t in page.tokens[start:end])
                    page_start = " ".join(t.text for t in page.tokens[:100])
                    contexts.append(
                        f"Candidate {number}: value={field.value_raw!r}; page={field.page_num}; "
                        f"page start: {page_start}; surrounding text: {context}"
                    )
                selection_text = "\n".join(contexts)
                selected: int | None = None
                if (
                    len(fields) <= 20
                    and len(contexts) == len(fields)
                    and len(selection_text) <= 30000
                ):
                    selection_request: LLMRequest[_CandidateSelection] = LLMRequest(
                        provider=resolved_provider,
                        model=resolved_model,
                        messages=[
                            Message(role="system", content=doc_type_spec.system_prompt),
                            Message(
                                role="user",
                                content=(
                                    f"Choose the candidate for {path!r} using the document "
                                    "instructions and evidence. Return the 1-based "
                                    "candidate_index, "
                                    "or null if the correct choice is ambiguous.\n" + selection_text
                                ),
                            ),
                        ],
                        response_schema=_CandidateSelection,
                        temperature=0,
                        max_tokens=settings.extract_max_tokens,
                        timeout_s=settings.extract_timeout_s,
                        max_retries=settings.extract_max_retries,
                        caller_service="extract",
                        run_id=run_id,
                        idempotency_key=(
                            f"{doc.doc_id}:{doc_type_spec.schema_version}:selection:"
                            + hashlib.sha256(selection_text.encode()).hexdigest()
                        ),
                    )
                    try:
                        selection = call_structured(selection_request, settings=llm_settings)
                    except _HANDLED_PROVIDER_ERRORS as exc:
                        token_input += exc.input_tokens or 0
                        token_output += exc.output_tokens or 0
                    else:
                        token_input += selection.usage.input_tokens
                        token_output += selection.usage.output_tokens
                        cost_usd += selection.usage.estimated_cost_usd
                        if isinstance(selection.parsed, _CandidateSelection):
                            selected = selection.parsed.candidate_index
                if selected is not None and 1 <= selected <= len(fields):
                    verified_fields.append(fields[selected - 1])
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
        rejected_fields = [
            r
            for r in batch_rejected
            if r.field_path not in by_path
            or (
                r.reason_code != ReasonCode.LLM_REFUSED
                and not r.reason_detail.startswith("Missing required field ")
            )
        ]
        substantive_paths = {
            r.field_path
            for r in rejected_fields
            if not r.reason_detail.startswith("Missing required field ")
        }
        rejected_fields = [
            r
            for r in rejected_fields
            if r.field_path not in substantive_paths
            or not r.reason_detail.startswith("Missing required field ")
        ]
        verified_fields, rejected_fields = _reconcile_outcome_fields(
            verified_fields,
            [*rejected_fields, *conflicts],
        )
        doc_status = "completed" if verified_fields and not rejected_fields else "partial"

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
    )
