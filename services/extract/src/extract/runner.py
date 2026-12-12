import time
import unicodedata
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from uuid import UUID

import psycopg
from pydantic import TypeAdapter
from pydantic_settings import BaseSettings, SettingsConfigDict

from core_verify import (
    DEFAULT_HTML_PAGE_MAX_CHARS,
    DocumentParseError,
    FieldCandidate,
    ParsedDocument,
    ReasonCode,
    TokenCitation,
    VerificationReport,
    verify_extraction,
    verify_extraction_with_scale_guard,
)
from core_verify.scale import citation_scope
from extract.config import ExtractSettings
from extract.doc_types import UnknownDocTypeError, get_doc_type
from extract.engine import extract_document, parse_verified_document, record_period
from extract.errors import ExtractInputError
from extract.models import (
    DocumentExtractionOutcome,
    DocumentInput,
    ExtractRunSummary,
    ExtractStatusReport,
    RevalidationSummary,
    ReviewQueueItem,
    reason_priority,
)
from extract.store import (
    StoredVerifiedValue,
    apply_revalidation,
    cited_pages,
    completed_doc_keys,
    fetch_documents_by_ids,
    fetch_restored_file_hashes,
    load_manifest_documents,
    load_verified_for_revalidation,
    page_image_exists,
    persist_document_extraction,
    query_status_report,
)
from llm_adapter import MissingApiKeyError
from llm_adapter.breaker import reset_failure_streaks
from llm_adapter.config import ProviderName
from sourcetrace_platform.config import collect_secret_values
from sourcetrace_platform.logging import configure_logging, redact_secrets
from sourcetrace_platform.paths import artifacts_pages_dir, pages_cache_dir
from sourcetrace_platform.runs import RunContext, RunStatus, track_run

_CANDIDATE_LIST_ADAPTER = TypeAdapter(list[FieldCandidate])
_MAX_ERROR_DETAIL_LEN = 2000


class _VerifyPathSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Path("./data")


class _RunFailedSignal(Exception):
    """Internal signal so track_run records status='failed' on all-failed runs."""

    def __init__(self, message: str, summary: ExtractRunSummary) -> None:
        super().__init__(message)
        self.summary = summary


def _resolve_documents(
    settings: ExtractSettings,
    *,
    manifest_path: Path | None,
    doc_ids: Sequence[str],
    doc_type: str | None,
    limit: int | None,
) -> tuple[list[DocumentInput], list[tuple[str, str, str]]]:
    if doc_type is not None:
        get_doc_type(doc_type)
    rejected: list[tuple[str, str, str]] = []

    if doc_ids:
        docs = fetch_documents_by_ids(settings, doc_ids, rejected=rejected)
    elif manifest_path is not None:
        docs = load_manifest_documents(manifest_path, settings, rejected=rejected)
    else:
        docs = load_manifest_documents(
            settings.default_manifest_path(), settings, rejected=rejected
        )
    if not doc_ids:
        # A manifest does not know about restored files; their recorded hash lives in the database.
        restored = fetch_restored_file_hashes(settings, [doc.doc_id for doc in docs])
        docs = [
            doc.model_copy(update={"file_sha256": restored[doc.doc_id]})
            if doc.doc_id in restored
            else doc
            for doc in docs
        ]

    if doc_type is not None:
        docs = [doc for doc in docs if doc.doc_type == doc_type]
        rejected = [r for r in rejected if r[1] == doc_type]
    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}")
        docs = docs[:limit]
    return docs, rejected


def _resolve_run_status(
    *,
    docs_attempted: int,
    docs_succeeded: int,
    docs_partial: int,
    docs_failed: int,
) -> RunStatus:
    if docs_attempted == 0:
        return "completed"
    if docs_succeeded == 0 and docs_partial == 0 and docs_failed > 0:
        return "failed"
    if docs_partial > 0 or docs_failed > 0:
        return "partial"
    return "completed"


def _record_ctx_metrics(ctx: RunContext, summary: ExtractRunSummary) -> None:
    ctx.set_metric("docs_attempted", summary.docs_attempted)
    ctx.set_metric("docs_succeeded", summary.docs_succeeded)
    ctx.set_metric("docs_partial", summary.docs_partial)
    ctx.set_metric("docs_failed", summary.docs_failed)
    ctx.set_metric("docs_skipped", summary.docs_skipped)
    ctx.set_metric("docs_rendered", summary.docs_rendered)
    ctx.set_metric("total_fields", summary.total_fields)
    ctx.set_metric("verified_fields", summary.verified_fields)
    ctx.set_metric("review_fields", summary.review_fields)
    ctx.set_metric("refused_fields", summary.refused_fields)
    ctx.set_metric("ocr_pages", summary.ocr_pages)
    ctx.set_metric("token_input", summary.token_input)
    ctx.set_metric("token_output", summary.token_output)
    ctx.set_metric("cost_usd", float(summary.cost_usd))
    ctx.set_metric("duration_ms", summary.duration_ms)
    ctx.set_metric("verified_citation_rate", summary.verified_citation_rate)
    ctx.set_metric("review_queue_rate", summary.review_queue_rate)
    ctx.set_metric("refusal_rate", summary.refusal_rate)
    ctx.set_metric("ocr_page_rate", summary.ocr_page_rate)
    if summary.status == "partial":
        ctx.mark_partial()


def _build_run_summary(
    *,
    run_id: UUID,
    docs_attempted: int,
    docs_succeeded: int,
    docs_partial: int,
    docs_failed: int,
    outcomes: list[DocumentExtractionOutcome],
    duration_ms: int,
    docs_skipped: int = 0,
    docs_rendered: int = 0,
) -> ExtractRunSummary:
    total_fields = sum(o.total_fields for o in outcomes)
    verified_fields = sum(len(o.verified_fields) for o in outcomes)
    review_fields = sum(len(o.review_items) for o in outcomes)
    refused_fields = sum(
        sum(1 for item in o.review_items if item.reason_code == ReasonCode.LLM_REFUSED)
        for o in outcomes
    )
    ocr_pages = sum(o.ocr_pages for o in outcomes)
    total_pages = sum(len(o.pages) for o in outcomes)
    token_input = sum(o.token_input for o in outcomes)
    token_output = sum(o.token_output for o in outcomes)
    cost_usd = sum((o.cost_usd for o in outcomes), start=Decimal("0"))
    run_status = _resolve_run_status(
        docs_attempted=docs_attempted,
        docs_succeeded=docs_succeeded,
        docs_partial=docs_partial,
        docs_failed=docs_failed,
    )
    return ExtractRunSummary(
        run_id=run_id,
        status=run_status,
        docs_attempted=docs_attempted,
        docs_succeeded=docs_succeeded,
        docs_partial=docs_partial,
        docs_failed=docs_failed,
        total_fields=total_fields,
        verified_fields=verified_fields,
        review_fields=review_fields,
        refused_fields=refused_fields,
        ocr_pages=ocr_pages,
        total_pages=total_pages,
        token_input=token_input,
        token_output=token_output,
        cost_usd=cost_usd,
        duration_ms=duration_ms,
        verified_citation_rate=(
            round(verified_fields / total_fields, 4) if total_fields > 0 else 0.0
        ),
        review_queue_rate=(round(review_fields / total_fields, 4) if total_fields > 0 else 0.0),
        refusal_rate=(round(refused_fields / total_fields, 4) if total_fields > 0 else 0.0),
        ocr_page_rate=(round(ocr_pages / total_pages, 4) if total_pages > 0 else 0.0),
        document_outcomes=outcomes,
        docs_skipped=docs_skipped,
        docs_rendered=docs_rendered,
    )


def _render_pages_only(doc: DocumentInput, settings: ExtractSettings) -> None:
    """Parse a document without any model call so its page images exist on this machine."""
    parse_verified_document(
        doc.file_path,
        doc.doc_id,
        render_png_dir=settings.artifacts_pages_dir(),
        cache_dir=settings.pages_cache_dir(),
        html_page_max_chars=settings.extract_html_page_max_chars,
        expected_sha256=doc.expected_file_sha256,
    )


def _skip_unchanged_documents(
    docs: list[DocumentInput],
    *,
    settings: ExtractSettings,
    extractor_id: str,
) -> tuple[list[DocumentInput], list[DocumentInput], int]:
    """Split off documents already extracted to 'completed' for this schema, extractor and guards.

    doc_id is the content hash, so a completed row means the same bytes were fully extracted
    already under the current guard version. Partial and failed documents are not skipped and
    get retried.

    A skipped document must still be publishable from this machine: the report needs the page
    image of every cited page, and a fresh CI runner has none. When an image is missing the
    document is parsed again (no model call) to render it. If that fails, or still leaves a
    cited page without an image, the document is extracted normally instead of skipped.

    Returns (to extract, skipped, how many skipped documents had their page images rendered).
    """
    if not docs:
        return [], [], 0
    done = completed_doc_keys(settings, [d.doc_id for d in docs], extractor_id=extractor_id)
    candidates: list[DocumentInput] = []
    todo: list[DocumentInput] = []
    for doc in docs:
        try:
            schema_version = get_doc_type(doc.doc_type).schema_version
        except UnknownDocTypeError:
            todo.append(doc)
            continue
        (candidates if (doc.doc_id, schema_version) in done else todo).append(doc)

    pages = cited_pages(settings, [d.doc_id for d in candidates])
    skipped: list[DocumentInput] = []
    rendered = 0
    for doc in candidates:
        cited = pages.get(doc.doc_id, {})

        def missing(doc_id: str = doc.doc_id, cited: dict[int, str | None] = cited) -> list[int]:
            return [
                page
                for page, recorded in cited.items()
                if not page_image_exists(settings, doc_id, page, recorded)
            ]

        if missing():
            try:
                _render_pages_only(doc, settings)
            except (DocumentParseError, ExtractInputError, OSError):
                todo.append(doc)
                continue
            if missing():
                todo.append(doc)
                continue
            rendered += 1
        skipped.append(doc)
    todo_ids = {d.doc_id for d in todo}
    ordered = [d for d in docs if d.doc_id in todo_ids]
    return ordered, skipped, rendered


def run_extract(
    *,
    manifest_path: Path | None = None,
    doc_ids: Sequence[str] = (),
    doc_type: str | None = None,
    limit: int | None = None,
    provider: ProviderName | None = None,
    model: str | None = None,
    settings: ExtractSettings | None = None,
    trigger: str = "cli",
    force: bool = False,
) -> ExtractRunSummary:
    """Execute document parsing, LLM extraction, deterministic verification, and persistence.

    Documents already extracted to ``completed`` with the same schema version, extractor and
    guard version are skipped before any LLM call unless ``force`` is set. With ``force`` (or
    after a guard change) a verified value this run explicitly rejects is demoted to review.
    """
    resolved_settings = settings if settings is not None else ExtractSettings()
    logger = configure_logging("extract", resolved_settings)
    extra_secrets = collect_secret_values(resolved_settings)
    docs, rejected_docs = _resolve_documents(
        resolved_settings,
        manifest_path=manifest_path,
        doc_ids=doc_ids,
        doc_type=doc_type,
        limit=limit,
    )

    extractor_id = f"{provider or resolved_settings.extract_provider}:" + (
        model or resolved_settings.extract_model
    )
    skipped_docs: list[DocumentInput] = []
    docs_rendered = 0
    if not force:
        docs, skipped_docs, docs_rendered = _skip_unchanged_documents(
            docs, settings=resolved_settings, extractor_id=extractor_id
        )
        for skipped in skipped_docs:
            logger.info(
                "extract_document_skipped_unchanged",
                doc_id=skipped.doc_id,
                doc_type=skipped.doc_type,
                extractor_id=extractor_id,
            )

    start_mono = time.monotonic()

    try:
        with track_run("extract", trigger=trigger, settings=resolved_settings) as ctx:
            outcomes: list[DocumentExtractionOutcome] = []
            docs_succeeded = 0
            docs_partial = 0
            docs_failed = 0

            for rej_id, rej_type, rej_msg in rejected_docs:
                docs_failed += 1
                logger.error(
                    "extract_document_failed",
                    run_id=str(ctx.run_id),
                    doc_id=rej_id,
                    doc_type=rej_type,
                    error=redact_secrets(rej_msg, extra_secrets=extra_secrets)[
                        :_MAX_ERROR_DETAIL_LEN
                    ],
                )

            for position, doc in enumerate(docs):
                # A bad stretch inside one document must not count against the next one.
                reset_failure_streaks()
                try:
                    outcome = extract_document(
                        doc,
                        run_id=ctx.run_id,
                        settings=resolved_settings,
                        provider=provider,
                        model=model,
                    )
                    outcome = persist_document_extraction(
                        resolved_settings,
                        run_id=ctx.run_id,
                        outcome=outcome,
                        force=force,
                        flag_missing_required=True,
                    )
                except MissingApiKeyError:
                    raise
                except (
                    DocumentParseError,
                    UnknownDocTypeError,
                    ExtractInputError,
                    OSError,
                    psycopg.Error,
                ) as exc:
                    docs_failed += 1
                    logger.error(
                        "extract_document_failed",
                        run_id=str(ctx.run_id),
                        doc_id=doc.doc_id,
                        doc_type=doc.doc_type,
                        error=redact_secrets(
                            str(exc),
                            extra_secrets=extra_secrets,
                        )[:_MAX_ERROR_DETAIL_LEN],
                    )
                    continue

                outcomes.append(outcome)
                if outcome.status == "completed":
                    docs_succeeded += 1
                elif outcome.status == "partial":
                    docs_partial += 1
                else:
                    docs_failed += 1
                if outcome.provider_unavailable:
                    # The provider is down for now: do not burn time on the remaining documents.
                    remaining = docs[position + 1 :]
                    docs_failed += len(remaining)
                    for left in remaining:
                        logger.error(
                            "extract_document_skipped_provider_unavailable",
                            run_id=str(ctx.run_id),
                            doc_id=left.doc_id,
                            doc_type=left.doc_type,
                        )
                    break

            duration_ms = max(0, round((time.monotonic() - start_mono) * 1000))
            summary = _build_run_summary(
                run_id=ctx.run_id,
                docs_attempted=len(docs) + len(rejected_docs),
                docs_succeeded=docs_succeeded,
                docs_partial=docs_partial,
                docs_failed=docs_failed,
                outcomes=outcomes,
                duration_ms=duration_ms,
                docs_skipped=len(skipped_docs),
                docs_rendered=docs_rendered,
            )
            _record_ctx_metrics(ctx, summary)
            if summary.status == "failed":
                raise _RunFailedSignal("All documents in extract run failed", summary)
            return summary
    except _RunFailedSignal as exc:
        return exc.summary


def _resolve_verify_dirs(settings: ExtractSettings | None) -> tuple[Path, Path]:
    if settings is not None:
        return settings.artifacts_pages_dir(), settings.pages_cache_dir()
    data_dir = _VerifyPathSettings().data_dir
    return artifacts_pages_dir(data_dir), pages_cache_dir(data_dir)


def verify_candidates_file(
    *,
    file_path: Path,
    doc_id: str,
    candidates_path: Path,
    locale_hint: str | None = None,
    settings: ExtractSettings | None = None,
) -> VerificationReport:
    """Parse a document and deterministically verify a JSON list of FieldCandidate items."""
    render_png_dir, cache_dir = _resolve_verify_dirs(settings)
    candidates = _CANDIDATE_LIST_ADAPTER.validate_json(candidates_path.read_text(encoding="utf-8"))
    parsed_doc = parse_verified_document(
        file_path,
        doc_id,
        render_png_dir=render_png_dir,
        cache_dir=cache_dir,
        html_page_max_chars=(
            settings.extract_html_page_max_chars
            if settings is not None
            else DEFAULT_HTML_PAGE_MAX_CHARS
        ),
    )
    return verify_extraction(parsed_doc, candidates, locale_hint=locale_hint)


_STORED_SCALE_KEY = "scale_factor"


def _stored_scale_factor(value: StoredVerifiedValue) -> int:
    normalized = value.value_normalized
    if isinstance(normalized, dict):
        factor = normalized.get(_STORED_SCALE_KEY, 1)
        if isinstance(factor, int) and not isinstance(factor, bool) and factor >= 1:
            return factor
    return 1


def _scale_citation_for(
    parsed_doc: ParsedDocument, value: StoredVerifiedValue, factor: int
) -> TokenCitation | None:
    """Rebuild the scale evidence of a stored value from the document itself.

    The scale citation is not stored, so pick the declaration governing the cited tokens
    whose factor equals the stored one. The verifier then still checks that the cited words
    really state that scale.
    """
    if factor == 1 or value.page_num is None:
        return None
    scope = citation_scope(parsed_doc, value.page_num, value.token_ids)
    matching = [
        d for d in scope.declarations if d.factor == factor and d.page_num <= value.page_num
    ]
    if not matching:
        return None
    declaration = max(matching, key=lambda d: (not d.secondary, d.position))
    page = next((p for p in parsed_doc.pages if p.page_num == declaration.page_num), None)
    if page is None:
        return None
    tokens = [t for t in page.tokens if t.token_id in declaration.ids]
    return TokenCitation(
        page_num=declaration.page_num,
        token_ids=[t.token_id for t in tokens],
        source_quote=" ".join(t.text for t in tokens),
    )


def _stored_candidate(parsed_doc: ParsedDocument, value: StoredVerifiedValue) -> FieldCandidate:
    factor = _stored_scale_factor(value)
    citation = (
        TokenCitation(
            page_num=value.page_num,
            token_ids=value.token_ids,
            source_quote=value.source_quote or "",
        )
        if value.page_num is not None
        else None
    )
    return FieldCandidate(
        field_path=value.field_path,
        value=value.value_raw,
        value_type=value.value_type,
        currency=value.currency,
        scale_factor=factor,
        scale_citation=_scale_citation_for(parsed_doc, value, factor),
        citation=citation,
    )


def _normalized_words(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def stale_citation_detail(parsed_doc: ParsedDocument, value: StoredVerifiedValue) -> str | None:
    """Why a stored citation no longer points at its words in the document as parsed now.

    A change of the parser can renumber tokens, so ids stored earlier name nothing or other
    words. The stored quote was checked against the cited tokens when the value was verified;
    when the tokens now under the ids neither contain the quote nor sit inside it, the citation
    is lost, which says nothing about whether the value is right.
    """
    if value.page_num is None:
        return None
    page = next((p for p in parsed_doc.pages if p.page_num == value.page_num), None)
    if page is None:
        return f"page {value.page_num} is no longer in the document"
    by_id = {t.token_id: t for t in page.tokens}
    cited = [by_id[t] for t in dict.fromkeys(value.token_ids) if t in by_id]
    if not value.token_ids or len(cited) != len(set(value.token_ids)):
        return f"cited token ids are no longer on page {value.page_num}"
    quote = _normalized_words(value.source_quote or "")
    if not quote:
        return None
    spaced = _normalized_words(" ".join(t.text for t in cited))
    compact = spaced.replace(" ", "")
    if quote in spaced or quote.replace(" ", "") in compact:
        return None
    if spaced in quote or (compact and compact in quote.replace(" ", "")):
        return None
    return f"the words now under the cited ids ({spaced[:60]!r}) are not the stored quote"


def revalidate_verified(
    *,
    settings: ExtractSettings | None = None,
    doc_ids: Sequence[str] = (),
    doc_type: str | None = None,
    limit: int | None = None,
    dry_run: bool = False,
) -> RevalidationSummary:
    """Re-run the deterministic verifier over stored verified values; no model call.

    Every document-sourced verified value is rebuilt as a candidate from its stored citation
    and checked against the document under the current guards. Values that fail are removed
    from the verified set and queued for review with the guard's reason; values that pass are
    stamped with the current guard version. A value whose stored citation no longer points at
    its words (the parser numbers tokens differently now) is not judged: it is queued with
    CITATION_STALE to be extracted again, and counted apart from guard failures. With
    ``dry_run`` nothing is written.
    """
    resolved = settings if settings is not None else ExtractSettings()
    logger = configure_logging("extract", resolved)
    stored = load_verified_for_revalidation(resolved, doc_ids=doc_ids, doc_type=doc_type)
    ids = list(stored)
    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}")
        ids = ids[:limit]
    rejected_docs: list[tuple[str, str, str]] = []
    absent_docs: list[str] = []
    documents = {
        d.doc_id: d
        for d in fetch_documents_by_ids(resolved, ids, rejected=rejected_docs, missing=absent_docs)
    }
    summary = RevalidationSummary(dry_run=dry_run)
    summary.docs_failed += len(rejected_docs)
    summary.values_total = sum(len(stored[doc_id]) for doc_id in ids)
    for doc_id in ids:
        document = documents.get(doc_id)
        if document is None:
            if doc_id in absent_docs:
                # No document row, so no source to judge against: skipped like a missing file.
                summary.docs_skipped += 1
                summary.values_skipped += len(stored[doc_id])
                logger.warning("extract_revalidate_document_skipped", doc_id=doc_id, error="no row")
            continue
        values = stored[doc_id]
        try:
            spec = get_doc_type(document.doc_type)
            parsed_doc = parse_verified_document(
                document.file_path,
                doc_id,
                render_png_dir=resolved.artifacts_pages_dir(),
                cache_dir=resolved.pages_cache_dir(),
                html_page_max_chars=resolved.extract_html_page_max_chars,
                expected_sha256=document.expected_file_sha256,
            )
            stale = {
                v.extraction_id: detail
                for v in values
                if (detail := stale_citation_detail(parsed_doc, v)) is not None
            }
            with_citation = [
                v for v in values if v.page_num is not None and v.extraction_id not in stale
            ]
            record_end, record_form = record_period(document)
            report = verify_extraction_with_scale_guard(
                parsed_doc,
                [_stored_candidate(parsed_doc, v) for v in with_citation],
                locale_hint=document.locale_hint,
                scale_field_paths=[f.field_path for f in spec.fields if f.supports_scale],
                period_field_paths=[f.field_path for f in spec.fields if f.latest_period_only],
                total_field_paths=[f.field_path for f in spec.fields if f.consolidated_total],
                field_labels=spec.field_labels(),
                document_period_end=record_end,
                document_form_type=record_form,
            )
        except (FileNotFoundError, NotADirectoryError) as exc:
            # A source file that is gone cannot be judged. It is skipped and counted apart, with
            # its values, so the caller can see how much was left unchecked.
            summary.docs_skipped += 1
            summary.values_skipped += len(values)
            logger.warning(
                "extract_revalidate_document_skipped", doc_id=doc_id, error=str(exc)[:500]
            )
            continue
        except (DocumentParseError, OSError, UnknownDocTypeError, ExtractInputError) as exc:
            # A source that exists but cannot be read or parsed is a real error.
            summary.docs_failed += 1
            logger.error("extract_revalidate_document_failed", doc_id=doc_id, error=str(exc)[:500])
            continue
        summary.docs_checked += 1
        verdicts = {r.field_path: r for r in report.rejected}
        measured = {v.field_path: v for v in report.verified}
        kept: list[StoredVerifiedValue] = []
        demoted: list[tuple[StoredVerifiedValue, ReviewQueueItem]] = []
        for value in values:
            rejection = verdicts.get(value.field_path)
            if value.extraction_id in stale:
                code = ReasonCode.CITATION_STALE
                detail = stale[value.extraction_id]
                citation = _stored_candidate(parsed_doc, value).citation
            elif value.page_num is None:
                code, detail, citation = (
                    ReasonCode.NO_CITATION,
                    "Stored value has no citation",
                    None,
                )
            elif rejection is not None:
                code, detail = rejection.reason_code, rejection.reason_detail
                citation = _stored_candidate(parsed_doc, value).citation
            else:
                kept.append(value)
                continue
            demoted.append(
                (
                    value,
                    ReviewQueueItem(
                        doc_id=doc_id,
                        schema_version=value.schema_version,
                        field_path=value.field_path,
                        proposed_value=value.value_raw,
                        proposed_citation=citation,
                        reason_code=code,
                        reason_detail=(
                            f"Stored citation is stale after a parser change: {detail}"
                            if code == ReasonCode.CITATION_STALE
                            else f"Revalidated under newer guards: {detail}"
                        )[:_MAX_ERROR_DETAIL_LEN],
                        priority=reason_priority(code),
                    ),
                )
            )
            if code == ReasonCode.CITATION_STALE:
                summary.values_stale += 1
            else:
                summary.values_demoted += 1
                summary.demoted_by_reason[code.value] = (
                    summary.demoted_by_reason.get(code.value, 0) + 1
                )
        summary.values_checked += len(values)
        summary.values_kept += len(kept)
        if not dry_run:
            apply_revalidation(
                resolved,
                kept=kept,
                demoted=demoted,
                geometry={
                    v.extraction_id: (
                        measured[v.field_path].bbox_norm,
                        measured[v.field_path].bbox_precision,
                    )
                    for v in kept
                    if v.field_path in measured
                },
            )
        logger.info(
            "extract_revalidated_document",
            doc_id=doc_id,
            kept=len(kept),
            demoted=len(demoted),
            dry_run=dry_run,
        )
    return summary


def get_extract_status(settings: ExtractSettings | None = None) -> ExtractStatusReport:
    """Return aggregate status counts from Postgres and registered document types."""
    resolved_settings = settings if settings is not None else ExtractSettings()
    return query_status_report(resolved_settings)
