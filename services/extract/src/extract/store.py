import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import psycopg
from psycopg import sql

from core_verify import GUARD_VERSION, NormalizedNumeric, ReasonCode, VerifiedField
from extract.config import ExtractSettings
from extract.doc_types import UnknownDocTypeError, get_doc_type, list_doc_types
from extract.errors import DocumentPathError, SerializationError
from extract.models import (
    DocumentExtractionOutcome,
    DocumentInput,
    DocumentManifest,
    DocumentMetadata,
    DocumentPageRecord,
    ExtractStatusReport,
    ReviewQueueItem,
    reason_priority,
)
from sourcetrace_platform.db import get_connection
from sourcetrace_platform.paths import page_image_name

# Rejections that are a verdict of the guards on the cited evidence. When a rerun under new
# guards (or --force) produces one for a field that already holds a verified value, the old
# value is no longer trustworthy: it leaves the verified set and the field goes to review.
# Model-side failures (provider error, refusal, unusable output, no citation) say nothing
# about the old value, so it stays.
_SUPERSEDING_REASONS = frozenset(
    {
        ReasonCode.VALUE_MISMATCH,
        ReasonCode.SCALE_UNVERIFIED,
        ReasonCode.TOKEN_MISMATCH,
        ReasonCode.DATE_AMBIGUOUS,
        ReasonCode.OCR_LOW_CONFIDENCE,
    }
)
MISSING_REQUIRED_DETAIL = (
    "Required field has no verified value and the model returned no usable answer for it"
)


def _validate_safe_relative_path(raw_path: str) -> str:
    if not raw_path or "\x00" in raw_path or "\\" in raw_path:
        raise DocumentPathError(f"Invalid document file path: {raw_path!r}")
    posix = PurePosixPath(raw_path)
    raw_parts = raw_path.split("/")
    if any(part in ("", ".", "..") for part in raw_parts) or any(
        part in ("", ".", "..") for part in posix.parts
    ):
        raise DocumentPathError(f"Document path contains disallowed segments: {raw_path!r}")
    return posix.as_posix()


def resolve_document_path(
    raw_path: str,
    settings: ExtractSettings,
    *,
    manifest_dir: Path | None = None,
) -> Path:
    """Resolve a manifest or database document path safely onto the local filesystem."""
    if "\x00" in raw_path:
        raise DocumentPathError(f"Invalid null byte in path: {raw_path!r}")
    candidate = Path(raw_path)
    roots: list[Path] = [settings.ingest_root(), settings.data_dir]
    if manifest_dir is not None:
        roots.append(manifest_dir)

    if candidate.is_absolute():
        resolved = candidate.resolve()
        if not any(resolved.is_relative_to(root.resolve()) for root in roots):
            raise DocumentPathError(
                f"Absolute document path is outside allowed roots: {raw_path!r}"
            )
        return resolved

    clean_rel = _validate_safe_relative_path(raw_path)

    for root in [*roots, Path.cwd()]:
        resolved_root = root.resolve()
        target = (resolved_root / clean_rel).resolve()
        if target.is_relative_to(resolved_root) and target.is_file():
            return target

    ingest_root_resolved = settings.ingest_root().resolve()
    fallback = (ingest_root_resolved / clean_rel).resolve()
    if not fallback.is_relative_to(ingest_root_resolved):
        raise DocumentPathError(f"Resolved document path escapes ingest_root: {raw_path!r}")
    return fallback


def load_manifest_documents(
    manifest_path: Path,
    settings: ExtractSettings,
    *,
    rejected: list[tuple[str, str, str]] | None = None,
) -> list[DocumentInput]:
    """Load and validate DocumentInput entries from an ingest-docs manifest JSON file."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file does not exist: {manifest_path}")
    manifest = DocumentManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    manifest_dir = manifest_path.resolve().parent
    docs: list[DocumentInput] = []
    for entry in manifest.documents:
        try:
            file_path = resolve_document_path(
                entry.file_path,
                settings,
                manifest_dir=manifest_dir,
            )
            truth_path = (
                resolve_document_path(entry.ground_truth_path, settings, manifest_dir=manifest_dir)
                if entry.ground_truth_path
                else None
            )
        except DocumentPathError as exc:
            if rejected is None:
                raise
            rejected.append((entry.doc_id, entry.doc_type, str(exc)))
            continue
        docs.append(
            DocumentInput(
                doc_id=entry.doc_id,
                doc_type=entry.doc_type,
                mime_type=entry.mime_type,
                file_path=file_path,
                locale_hint=entry.locale_hint,
                ground_truth_path=truth_path,
                metadata=entry.metadata(),
            )
        )
    return docs


def _metadata_from_row(row: Sequence[Any]) -> DocumentMetadata | None:
    cik, accession, form_type, filing_date = row
    found = DocumentMetadata(
        cik=None if cik is None else str(cik).strip() or None,
        accession_number=None if accession is None else str(accession).strip() or None,
        form_type=None if form_type is None else str(form_type).strip() or None,
        filing_date=filing_date,
    )
    return None if found.is_empty() else found


def fetch_restored_file_hashes(settings: ExtractSettings, doc_ids: Sequence[str]) -> dict[str, str]:
    """Return the recorded file hash for each requested document whose file was restored."""
    if not doc_ids:
        return {}
    with get_connection("extract", settings=settings) as conn:
        rows = conn.execute(
            """
            SELECT doc_id, file_sha256
            FROM ingest_docs.documents
            WHERE doc_id = ANY(%s) AND file_sha256 IS NOT NULL
            """,
            (list(dict.fromkeys(doc_ids)),),
        ).fetchall()
    return {str(row[0]).strip(): str(row[1]).strip() for row in rows}


def fetch_documents_by_ids(
    settings: ExtractSettings,
    doc_ids: Sequence[str],
    *,
    rejected: list[tuple[str, str, str]] | None = None,
    missing: list[str] | None = None,
) -> list[DocumentInput]:
    """Fetch read-only document rows from ingest_docs.documents for the requested doc_ids.

    With ``missing`` given, ids that have no row are appended to it instead of raising.
    """
    if not doc_ids:
        return []
    requested = list(dict.fromkeys(doc_ids))
    with get_connection("extract", settings=settings) as conn:
        rows = conn.execute(
            """
            SELECT doc_id, doc_type, mime_type, file_path, locale_hint, ground_truth_path,
                   cik, accession_number, form_type, filing_date, file_sha256
            FROM ingest_docs.documents
            WHERE doc_id = ANY(%s)
            """,
            (requested,),
        ).fetchall()

    by_id: dict[str, DocumentInput] = {}
    failed_ids: set[str] = set()
    for row in rows:
        doc_id = str(row[0]).strip()
        raw_file_path = str(row[3])
        raw_truth_path = str(row[5]) if row[5] is not None else None
        try:
            by_id[doc_id] = DocumentInput(
                doc_id=doc_id,
                doc_type=str(row[1]),
                mime_type=str(row[2]),
                file_path=resolve_document_path(raw_file_path, settings),
                locale_hint=str(row[4]) if row[4] is not None else None,
                ground_truth_path=(
                    resolve_document_path(raw_truth_path, settings) if raw_truth_path else None
                ),
                metadata=_metadata_from_row(row[6:10]),
                file_sha256=str(row[10]).strip() if row[10] is not None else None,
            )
        except DocumentPathError as exc:
            if rejected is None:
                raise
            rejected.append((doc_id, str(row[1]), str(exc)))
            failed_ids.add(doc_id)

    absent = [doc_id for doc_id in requested if doc_id not in by_id and doc_id not in failed_ids]
    if absent and missing is not None:
        missing.extend(absent)
    elif absent:
        raise ValueError(f"Requested doc_id(s) not found in ingest_docs.documents: {absent}")

    return [by_id[doc_id] for doc_id in requested if doc_id in by_id]


def _upsert_document_pages(
    conn: psycopg.Connection[Any],
    pages: Sequence[DocumentPageRecord],
) -> None:
    for page in pages:
        conn.execute(
            """
            INSERT INTO extract.document_pages (
                doc_id, page_num, width_pt, height_pt, rotation_applied,
                ocr_used, ocr_confidence, page_text_preview, tokens_sha256, image_path
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (doc_id, page_num) DO UPDATE SET
                width_pt = EXCLUDED.width_pt,
                height_pt = EXCLUDED.height_pt,
                rotation_applied = EXCLUDED.rotation_applied,
                ocr_used = EXCLUDED.ocr_used,
                ocr_confidence = EXCLUDED.ocr_confidence,
                page_text_preview = EXCLUDED.page_text_preview,
                tokens_sha256 = EXCLUDED.tokens_sha256,
                image_path = EXCLUDED.image_path
            """,
            (
                page.doc_id,
                page.page_num,
                page.width_pt,
                page.height_pt,
                page.rotation_applied,
                page.ocr_used,
                page.ocr_confidence,
                page.page_text_preview,
                page.tokens_sha256,
                page.image_path,
            ),
        )


def _normalize_outcome_fields(
    outcome: DocumentExtractionOutcome,
) -> tuple[list[VerifiedField], list[ReviewQueueItem], int, int]:
    review_by_path: dict[str, ReviewQueueItem] = {}
    for item in outcome.review_items:
        existing = review_by_path.get(item.field_path)
        if existing is None or item.priority < existing.priority:
            review_by_path[item.field_path] = item

    verified_counts = Counter(vf.field_path for vf in outcome.verified_fields)
    dedup_verified: list[VerifiedField] = []
    for field in outcome.verified_fields:
        if field.field_path in review_by_path:
            continue
        if verified_counts[field.field_path] > 1:
            review_by_path[field.field_path] = ReviewQueueItem(
                doc_id=outcome.doc_id,
                schema_version=outcome.schema_version,
                field_path=field.field_path,
                proposed_value=None,
                proposed_citation=None,
                reason_code=ReasonCode.SCHEMA_INVALID,
                reason_detail=f"Duplicate verified field_path {field.field_path!r}",
                priority=reason_priority(ReasonCode.SCHEMA_INVALID),
            )
            continue
        dedup_verified.append(field)

    dedup_review_items = sorted(
        review_by_path.values(),
        key=lambda item: (item.priority, item.field_path),
    )
    total_fields = len(dedup_verified) + len(dedup_review_items)
    refused_count = sum(
        1 for item in dedup_review_items if item.reason_code == ReasonCode.LLM_REFUSED
    )
    return dedup_verified, dedup_review_items, total_fields, refused_count


def _upsert_extraction_run(
    conn: psycopg.Connection[Any],
    *,
    run_id: UUID,
    outcome: DocumentExtractionOutcome,
    total_fields: int,
    verified_count: int,
    review_count: int,
    refused_count: int,
) -> UUID:
    row = conn.execute(
        """
        INSERT INTO extract.extraction_runs (
            doc_run_id, run_id, doc_id, extractor_id, schema_version, status,
            total_fields, verified_fields, review_fields, refused_fields,
            ocr_pages, token_input, token_output, cost_usd, duration_ms,
            started_at, finished_at, guard_version
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (run_id, doc_id) DO UPDATE SET
            extractor_id = EXCLUDED.extractor_id,
            schema_version = EXCLUDED.schema_version,
            status = EXCLUDED.status,
            total_fields = EXCLUDED.total_fields,
            verified_fields = EXCLUDED.verified_fields,
            review_fields = EXCLUDED.review_fields,
            refused_fields = EXCLUDED.refused_fields,
            ocr_pages = EXCLUDED.ocr_pages,
            token_input = EXCLUDED.token_input,
            token_output = EXCLUDED.token_output,
            cost_usd = EXCLUDED.cost_usd,
            duration_ms = EXCLUDED.duration_ms,
            started_at = EXCLUDED.started_at,
            finished_at = EXCLUDED.finished_at,
            guard_version = EXCLUDED.guard_version
        RETURNING doc_run_id
        """,
        (
            outcome.doc_run_id,
            run_id,
            outcome.doc_id,
            outcome.extractor_id,
            outcome.schema_version,
            outcome.status,
            total_fields,
            verified_count,
            review_count,
            refused_count,
            outcome.ocr_pages,
            outcome.token_input,
            outcome.token_output,
            outcome.cost_usd,
            outcome.duration_ms,
            outcome.started_at,
            outcome.finished_at,
            GUARD_VERSION,
        ),
    ).fetchone()
    if row is None:
        raise RuntimeError("INSERT INTO extract.extraction_runs did not return doc_run_id")
    return UUID(str(row[0]))


def _serialize_normalized_value(field: VerifiedField) -> str:
    if isinstance(field.value_normalized, NormalizedNumeric):
        return field.value_normalized.model_dump_json()
    return json.dumps(field.value_normalized, allow_nan=False)


def _citation_id(outcome: DocumentExtractionOutcome, field: VerifiedField) -> UUID:
    identity = "|".join(
        (
            outcome.doc_id,
            outcome.schema_version,
            field.field_path,
            str(field.page_num),
            ",".join(field.token_ids),
        )
    )
    return uuid5(NAMESPACE_URL, f"sourcetrace:citation:{identity}")


def _upsert_verified_and_citations(
    conn: psycopg.Connection[Any],
    *,
    doc_run_id: UUID,
    outcome: DocumentExtractionOutcome,
    verified_fields: Sequence[VerifiedField],
) -> list[str]:
    verified_paths: list[str] = []
    for field in verified_fields:
        verified_paths.append(field.field_path)
        currency_code = field.currency.strip().upper()[:3] if field.currency else None
        is_metadata = field.provenance == "metadata"
        citation_unchanged = (
            "TRUE"
            if is_metadata
            else """EXISTS (
                        SELECT 1 FROM extract.citations AS c
                        WHERE c.extraction_id = extract.verified_extractions.extraction_id
                          AND c.page_num = %s
                          AND c.bbox_norm = %s::real[]
                          AND c.token_ids = %s::text[]
                          AND c.source_quote = %s
                          AND c.match_method = %s
                          AND c.match_score = %s::real
                          AND c.bbox_precision = %s
                     )"""
        )
        citation_params: tuple[Any, ...] = (
            ()
            if is_metadata
            else (
                field.page_num,
                list(field.bbox_norm),
                list(field.token_ids),
                field.source_quote,
                field.match_method,
                field.match_score,
                field.bbox_precision,
            )
        )
        row = conn.execute(
            f"""
            INSERT INTO extract.verified_extractions (
                extraction_id, doc_run_id, doc_id, doc_type, schema_version,
                field_path, value_raw, value_normalized, value_type, currency, verified_at,
                provenance, provenance_detail, guard_version
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (doc_id, schema_version, field_path) DO UPDATE SET
                doc_run_id = EXCLUDED.doc_run_id,
                doc_type = EXCLUDED.doc_type,
                value_raw = EXCLUDED.value_raw,
                value_normalized = EXCLUDED.value_normalized,
                value_type = EXCLUDED.value_type,
                currency = EXCLUDED.currency,
                provenance = EXCLUDED.provenance,
                provenance_detail = EXCLUDED.provenance_detail,
                guard_version = EXCLUDED.guard_version,
                verified_at = CASE
                    WHEN extract.verified_extractions.doc_type = EXCLUDED.doc_type
                     AND extract.verified_extractions.value_raw = EXCLUDED.value_raw
                     AND extract.verified_extractions.value_normalized = EXCLUDED.value_normalized
                     AND extract.verified_extractions.value_type = EXCLUDED.value_type
                     AND extract.verified_extractions.currency IS NOT DISTINCT FROM
                         EXCLUDED.currency
                     AND extract.verified_extractions.provenance = EXCLUDED.provenance
                     AND extract.verified_extractions.provenance_detail IS NOT DISTINCT FROM
                         EXCLUDED.provenance_detail
                     AND {citation_unchanged}
                    THEN extract.verified_extractions.verified_at
                    ELSE EXCLUDED.verified_at
                END
            RETURNING extraction_id
            """,
            (
                uuid4(),
                doc_run_id,
                outcome.doc_id,
                outcome.doc_type,
                outcome.schema_version,
                field.field_path,
                field.value_raw,
                _serialize_normalized_value(field),
                field.value_type,
                currency_code,
                outcome.finished_at,
                field.provenance,
                field.provenance_detail,
                GUARD_VERSION,
                *citation_params,
            ),
        ).fetchone()
        if row is None:
            raise RuntimeError(
                "INSERT INTO extract.verified_extractions did not return extraction_id"
            )
        extraction_id = UUID(str(row[0]))

        conn.execute(
            "DELETE FROM extract.citations WHERE extraction_id = %s",
            (extraction_id,),
        )
        if is_metadata:
            continue
        conn.execute(
            """
            INSERT INTO extract.citations (
                citation_id, extraction_id, doc_id, page_num,
                bbox_norm, token_ids, source_quote, match_method, match_score, bbox_precision
            )
            VALUES (%s, %s, %s, %s, %s::real[], %s::text[], %s, %s, %s, %s)
            """,
            (
                _citation_id(outcome, field),
                extraction_id,
                outcome.doc_id,
                field.page_num,
                list(field.bbox_norm),
                list(field.token_ids),
                field.source_quote,
                field.match_method,
                field.match_score,
                field.bbox_precision,
            ),
        )
    return verified_paths


def _serialize_proposed_value(value: str | float | int | Decimal | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise SerializationError(
                f"Non-finite Decimal value cannot be serialized as JSON: {value!r}"
            )
        return json.dumps(str(value), allow_nan=False)
    return json.dumps(value, allow_nan=False)


def _upsert_review_queue(
    conn: psycopg.Connection[Any],
    *,
    doc_run_id: UUID,
    created_at: datetime,
    review_items: Sequence[ReviewQueueItem],
    insert_only: bool = False,
) -> list[str]:
    review_paths: list[str] = []
    for item in review_items:
        review_paths.append(item.field_path)
        citation_json = (
            item.proposed_citation.model_dump_json() if item.proposed_citation is not None else None
        )
        query = """
            INSERT INTO extract.review_queue (
                review_id, doc_run_id, doc_id, schema_version, field_path,
                proposed_value, proposed_citation, reason_code, reason_detail,
                priority, status, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, 'pending', %s)
            ON CONFLICT (doc_id, schema_version, field_path) DO UPDATE SET
                doc_run_id = EXCLUDED.doc_run_id,
                proposed_value = EXCLUDED.proposed_value,
                proposed_citation = EXCLUDED.proposed_citation,
                reason_code = EXCLUDED.reason_code,
                reason_detail = EXCLUDED.reason_detail,
                priority = EXCLUDED.priority,
                status = CASE
                    WHEN extract.review_queue.reason_code IS DISTINCT FROM
                           EXCLUDED.reason_code
                      OR extract.review_queue.proposed_value IS DISTINCT FROM
                           EXCLUDED.proposed_value
                    THEN 'pending' ELSE extract.review_queue.status END,
                created_at = CASE
                    WHEN extract.review_queue.reason_code IS DISTINCT FROM
                           EXCLUDED.reason_code
                      OR extract.review_queue.proposed_value IS DISTINCT FROM
                           EXCLUDED.proposed_value
                    THEN EXCLUDED.created_at ELSE extract.review_queue.created_at END
        """
        if insert_only:
            query = query.split("ON CONFLICT")[0] + "ON CONFLICT DO NOTHING"
        conn.execute(
            query,
            (
                uuid4(),
                doc_run_id,
                item.doc_id,
                item.schema_version,
                item.field_path,
                _serialize_proposed_value(item.proposed_value),
                citation_json,
                item.reason_code.value,
                item.reason_detail,
                item.priority,
                created_at,
            ),
        )
    return review_paths


def _delete_stale_table_rows(
    conn: psycopg.Connection[Any],
    table_name: str,
    *,
    doc_id: str,
    schema_version: str,
    keep_paths: Sequence[str],
) -> None:
    table_ident = sql.Identifier("extract", table_name)
    if keep_paths:
        conn.execute(
            sql.SQL(
                "DELETE FROM {} WHERE doc_id = %s AND schema_version = %s "
                "AND NOT (field_path = ANY(%s))"
            ).format(table_ident),
            (doc_id, schema_version, list(keep_paths)),
        )
        return
    conn.execute(
        sql.SQL("DELETE FROM {} WHERE doc_id = %s AND schema_version = %s").format(table_ident),
        (doc_id, schema_version),
    )


def _reconcile_stale_rows(
    conn: psycopg.Connection[Any],
    *,
    doc_id: str,
    schema_version: str,
    review_paths: list[str],
) -> None:
    """Drop review rows the new run no longer raises.

    Verified rows are never deleted here: a verified (doc_id, schema_version, field_path) is
    only ever replaced when a later run verifies a different value for that path (the upsert).
    A failed or schema-invalid run therefore cannot erase earlier verified facts; doc_id is the
    content hash, so changed content arrives as a different doc_id.
    """
    _delete_stale_table_rows(
        conn,
        "review_queue",
        doc_id=doc_id,
        schema_version=schema_version,
        keep_paths=review_paths,
    )


def _existing_paths(
    conn: psycopg.Connection[Any], *, doc_id: str, schema_version: str
) -> tuple[set[str], set[str]]:
    verified = {
        str(row[0])
        for row in conn.execute(
            "SELECT field_path FROM extract.verified_extractions "
            "WHERE doc_id = %s AND schema_version = %s",
            (doc_id, schema_version),
        ).fetchall()
    }
    queued = {
        str(row[0])
        for row in conn.execute(
            "SELECT field_path FROM extract.review_queue WHERE doc_id = %s AND schema_version = %s",
            (doc_id, schema_version),
        ).fetchall()
    }
    return verified, queued


def completed_doc_keys(
    settings: ExtractSettings,
    doc_ids: Sequence[str],
    *,
    extractor_id: str,
    guard_version: str = GUARD_VERSION,
) -> set[tuple[str, str]]:
    """Return (doc_id, schema_version) pairs already extracted to 'completed'.

    Only runs by this extractor under this guard version count: a guard change must
    re-extract, and runs recorded before guard versions existed (NULL) never match.
    A document with a pending stale-citation review item does not count either, since
    revalidation sent those values back to be extracted again.
    """
    if not doc_ids:
        return set()
    with get_connection("extract", settings=settings) as conn:
        rows = conn.execute(
            "SELECT DISTINCT r.doc_id, r.schema_version FROM extract.extraction_runs r "
            "WHERE r.doc_id = ANY(%s) AND r.extractor_id = %s AND r.status = 'completed' "
            "AND r.guard_version = %s "
            "AND NOT EXISTS (SELECT 1 FROM extract.review_queue q "
            "WHERE q.doc_id = r.doc_id AND q.schema_version = r.schema_version "
            "AND q.status = 'pending' AND q.reason_code = %s)",
            (list(doc_ids), extractor_id, guard_version, ReasonCode.CITATION_STALE.value),
        ).fetchall()
    return {(str(row[0]).strip(), str(row[1])) for row in rows}


def cited_pages(
    settings: ExtractSettings, doc_ids: Sequence[str]
) -> dict[str, dict[int, str | None]]:
    """Map doc_id -> {cited page -> recorded image path} for document-sourced citations."""
    if not doc_ids:
        return {}
    with get_connection("extract", settings=settings) as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT c.doc_id, c.page_num, dp.image_path
            FROM extract.citations AS c
            LEFT JOIN extract.document_pages AS dp
              ON dp.doc_id = c.doc_id AND dp.page_num = c.page_num
            WHERE c.doc_id = ANY(%s)
            """,
            (list(doc_ids),),
        ).fetchall()
    pages: dict[str, dict[int, str | None]] = {}
    for doc_id, page_num, image_path in rows:
        pages.setdefault(str(doc_id).strip(), {})[int(page_num)] = (
            None if image_path is None else str(image_path)
        )
    return pages


def page_image_exists(
    settings: ExtractSettings, doc_id: str, page_num: int, recorded: str | None = None
) -> bool:
    """True when the rendered PNG of a page is on disk where the report looks for it."""
    candidates = [settings.artifacts_pages_dir() / page_image_name(doc_id, page_num)]
    if recorded:
        path = Path(recorded)
        candidates.append(path if path.is_absolute() else settings.data_dir / path)
    return any(candidate.is_file() for candidate in candidates)


def _is_superseding(item: ReviewQueueItem) -> bool:
    if item.reason_code in _SUPERSEDING_REASONS:
        return True
    return item.reason_code == ReasonCode.SCHEMA_INVALID and "onflicting" in item.reason_detail


def _with_missing_required_items(
    conn: psycopg.Connection[Any], outcome: DocumentExtractionOutcome
) -> DocumentExtractionOutcome:
    """Give every required field that ended with no value and no review row a review row.

    A gap must be visible: otherwise a required field the model never answered would vanish,
    and the stale-row cleanup below would even delete its older review row.
    """
    if outcome.provider_unavailable:
        return outcome
    try:
        spec = get_doc_type(outcome.doc_type)
    except UnknownDocTypeError:
        return outcome
    existing_verified, _ = _existing_paths(
        conn, doc_id=outcome.doc_id, schema_version=outcome.schema_version
    )
    covered = (
        existing_verified
        | {v.field_path for v in outcome.verified_fields}
        | {i.field_path for i in outcome.review_items}
    )
    extra = [
        ReviewQueueItem(
            doc_id=outcome.doc_id,
            schema_version=outcome.schema_version,
            field_path=field.field_path,
            proposed_value=None,
            proposed_citation=None,
            reason_code=ReasonCode.NO_CITATION,
            reason_detail=MISSING_REQUIRED_DETAIL,
            priority=reason_priority(ReasonCode.NO_CITATION),
        )
        for field in spec.fields
        if field.required and field.field_path not in covered
    ]
    if not extra:
        return outcome
    review_items = [*outcome.review_items, *extra]
    return replace(
        outcome,
        review_items=review_items,
        total_fields=len(outcome.verified_fields) + len(review_items),
    )


def _demote_superseded(
    conn: psycopg.Connection[Any],
    *,
    doc_run_id: UUID,
    outcome: DocumentExtractionOutcome,
    review_items: Sequence[ReviewQueueItem],
    verified_paths: Sequence[str],
    force: bool,
) -> list[str]:
    """Move verified values this run explicitly rejected to review.

    Eligible are values this run did not replace and that were verified under other guards
    (or any of them with ``force``). Only guard verdicts count; see ``_SUPERSEDING_REASONS``.
    """
    rows = conn.execute(
        "SELECT field_path, guard_version FROM extract.verified_extractions "
        "WHERE doc_id = %s AND schema_version = %s AND provenance = 'document'",
        (outcome.doc_id, outcome.schema_version),
    ).fetchall()
    replaced = set(verified_paths)
    eligible = {
        str(path)
        for path, guard in rows
        if str(path) not in replaced and (force or guard != GUARD_VERSION)
    }
    demoted_items = [i for i in review_items if i.field_path in eligible and _is_superseding(i)]
    if not demoted_items:
        return []
    paths = [item.field_path for item in demoted_items]
    conn.execute(
        "DELETE FROM extract.verified_extractions "
        "WHERE doc_id = %s AND schema_version = %s AND field_path = ANY(%s)",
        (outcome.doc_id, outcome.schema_version, paths),
    )
    _upsert_review_queue(
        conn, doc_run_id=doc_run_id, created_at=outcome.finished_at, review_items=demoted_items
    )
    return paths


def persist_document_extraction(
    settings: ExtractSettings,
    *,
    run_id: UUID,
    outcome: DocumentExtractionOutcome,
    force: bool = False,
    flag_missing_required: bool = False,
) -> DocumentExtractionOutcome:
    """Persist one document's pages, run stats, verified facts, citations, and review items.

    With ``flag_missing_required`` a required field that ended with neither a value nor a
    review row gains one, so the gap is visible. The outcome is returned as stored, so the
    caller's counts match the database.
    """
    with get_connection("extract", settings=settings) as conn:
        if flag_missing_required:
            outcome = _with_missing_required_items(conn, outcome)
        dedup_verified, dedup_review_items, total_fields, refused_count = _normalize_outcome_fields(
            outcome
        )
        _upsert_document_pages(conn, outcome.pages)
        doc_run_id = _upsert_extraction_run(
            conn,
            run_id=run_id,
            outcome=outcome,
            total_fields=total_fields,
            verified_count=len(dedup_verified),
            review_count=len(dedup_review_items),
            refused_count=refused_count,
        )
        # Verified facts are written first, so a provider failure later in the same document
        # (or a partial run) never discards what earlier chunks already verified.
        verified_paths = _upsert_verified_and_citations(
            conn,
            doc_run_id=doc_run_id,
            outcome=outcome,
            verified_fields=dedup_verified,
        )
        _demote_superseded(
            conn,
            doc_run_id=doc_run_id,
            outcome=outcome,
            review_items=dedup_review_items,
            verified_paths=verified_paths,
            force=force,
        )
        existing_verified, existing_queued = _existing_paths(
            conn, doc_id=outcome.doc_id, schema_version=outcome.schema_version
        )
        if any(item.reason_code == ReasonCode.LLM_ERROR for item in dedup_review_items):
            # Transient provider failure: keep existing review rows intact, and only queue
            # fields that have neither a verified value nor a review row.
            existing = existing_verified | existing_queued
            _upsert_review_queue(
                conn,
                doc_run_id=doc_run_id,
                created_at=outcome.finished_at,
                review_items=[i for i in dedup_review_items if i.field_path not in existing],
                insert_only=True,
            )
            if not conn.autocommit:
                conn.commit()
            return outcome
        # A previously verified value stays authoritative: do not queue a contradicting review
        # row for a path whose verified fact this run did not replace.
        retained = existing_verified - set(verified_paths)
        review_paths = _upsert_review_queue(
            conn,
            doc_run_id=doc_run_id,
            created_at=outcome.finished_at,
            review_items=[i for i in dedup_review_items if i.field_path not in retained],
        )
        _reconcile_stale_rows(
            conn,
            doc_id=outcome.doc_id,
            schema_version=outcome.schema_version,
            review_paths=review_paths,
        )
        if not conn.autocommit:
            conn.commit()
    return outcome


@dataclass(slots=True)
class StoredVerifiedValue:
    """One document-sourced verified value with its citation, as stored."""

    extraction_id: UUID
    doc_run_id: UUID
    doc_id: str
    doc_type: str
    schema_version: str
    field_path: str
    value_raw: str
    value_normalized: Any
    value_type: str
    currency: str | None
    page_num: int | None
    token_ids: list[str]
    source_quote: str | None


def load_verified_for_revalidation(
    settings: ExtractSettings,
    *,
    doc_ids: Sequence[str] = (),
    doc_type: str | None = None,
) -> dict[str, list[StoredVerifiedValue]]:
    """Document-sourced verified values grouped by doc_id (metadata values have no citation)."""
    query = """
        SELECT ve.extraction_id, ve.doc_run_id, ve.doc_id, ve.doc_type, ve.schema_version,
               ve.field_path, ve.value_raw, ve.value_normalized, ve.value_type, ve.currency,
               c.page_num, c.token_ids, c.source_quote
        FROM extract.verified_extractions AS ve
        LEFT JOIN extract.citations AS c ON c.extraction_id = ve.extraction_id
        WHERE ve.provenance = 'document'
    """
    params: list[Any] = []
    if doc_ids:
        query += " AND ve.doc_id = ANY(%s)"
        params.append(list(doc_ids))
    if doc_type is not None:
        query += " AND ve.doc_type = %s"
        params.append(doc_type)
    query += " ORDER BY ve.doc_id, ve.field_path"
    with get_connection("extract", settings=settings) as conn:
        rows = conn.execute(query, params).fetchall()
    grouped: dict[str, list[StoredVerifiedValue]] = {}
    for row in rows:
        doc_id = str(row[2]).strip()
        grouped.setdefault(doc_id, []).append(
            StoredVerifiedValue(
                extraction_id=UUID(str(row[0])),
                doc_run_id=UUID(str(row[1])),
                doc_id=doc_id,
                doc_type=str(row[3]),
                schema_version=str(row[4]),
                field_path=str(row[5]),
                value_raw=str(row[6]),
                value_normalized=row[7],
                value_type=str(row[8]),
                currency=None if row[9] is None else str(row[9]).strip(),
                page_num=None if row[10] is None else int(row[10]),
                token_ids=[] if row[11] is None else [str(t) for t in row[11]],
                source_quote=None if row[12] is None else str(row[12]),
            )
        )
    return grouped


def apply_revalidation(
    settings: ExtractSettings,
    *,
    kept: Sequence[StoredVerifiedValue],
    demoted: Sequence[tuple[StoredVerifiedValue, ReviewQueueItem]],
    geometry: Mapping[UUID, tuple[Sequence[float], str]] | None = None,
) -> None:
    """Stamp surviving values with the current guard version; demote the rest to review.

    ``geometry`` maps a kept value to the box and precision measured on the page as it was
    parsed now, so a citation keeps pointing at the same words on the re-rendered page.
    """
    with get_connection("extract", settings=settings) as conn:
        if kept:
            conn.execute(
                "UPDATE extract.verified_extractions SET guard_version = %s "
                "WHERE extraction_id = ANY(%s)",
                (GUARD_VERSION, [v.extraction_id for v in kept]),
            )
        for extraction_id, (bbox, precision) in (geometry or {}).items():
            conn.execute(
                "UPDATE extract.citations SET bbox_norm = %s::real[], bbox_precision = %s "
                "WHERE extraction_id = %s",
                (list(bbox), precision, extraction_id),
            )
        now = datetime.now(UTC)
        for value, item in demoted:
            conn.execute(
                "DELETE FROM extract.verified_extractions WHERE extraction_id = %s",
                (value.extraction_id,),
            )
            _upsert_review_queue(
                conn, doc_run_id=value.doc_run_id, created_at=now, review_items=[item]
            )
        if not conn.autocommit:
            conn.commit()


def query_status_report(settings: ExtractSettings) -> ExtractStatusReport:
    """Query aggregate extraction run, verified field, and review queue statistics."""
    with get_connection("extract", settings=settings) as conn:
        run_rows = conn.execute(
            "SELECT status, COUNT(*) FROM extract.extraction_runs GROUP BY status"
        ).fetchall()
        verified_row = conn.execute("SELECT COUNT(*) FROM extract.verified_extractions").fetchone()
        review_rows = conn.execute(
            """
            SELECT reason_code, COUNT(*)
            FROM extract.review_queue
            WHERE status = 'pending'
            GROUP BY reason_code
            ORDER BY COUNT(*) DESC, reason_code ASC
            """
        ).fetchall()

    runs_by_status = {str(row[0]): int(row[1]) for row in run_rows}
    review_by_reason = {str(row[0]): int(row[1]) for row in review_rows}
    return ExtractStatusReport(
        total_runs=sum(runs_by_status.values()),
        runs_by_status=runs_by_status,
        verified_extractions=int(verified_row[0]) if verified_row else 0,
        pending_review_items=sum(review_by_reason.values()),
        review_by_reason=review_by_reason,
        registered_doc_types=list_doc_types(),
    )
