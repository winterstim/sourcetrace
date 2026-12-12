import hashlib
import json
import os
import re
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath
from typing import Any, cast
from uuid import UUID

import psycopg
import pymupdf
import structlog

from ingest_docs.config import IngestDocsSettings
from ingest_docs.models import (
    DocType,
    IngestManifest,
    ManifestDocument,
    MimeType,
    QuarantineRecord,
    RunStatus,
    SourceItem,
    StoredDocumentRecord,
)
from sourcetrace_platform.db import get_connection

MAX_PDF_BYTES = 50 * 1024 * 1024
MAX_HTML_BYTES = 25 * 1024 * 1024
MAX_PDF_PAGES = 500
# SEC's bot-manager appends a script tag with a random src just before </body></html>
# on every response, so the same filing hashes differently on every fetch.
_BOT_SCRIPT_RE = re.compile(
    rb'<script\s+type="text/javascript"\s+src="/[A-Za-z0-9/_-]+"\s*></script>\s*(?=</body>)',
    re.IGNORECASE,
)
# Largest size gap accepted between a stored filing and a refetch with the script removed.
_BOT_SCRIPT_SIZE_SLACK = 1024
logger = structlog.get_logger("ingest_docs.storage")
_MAX_QUARANTINE_NAME_LEN = 150


def compute_sha256(data: bytes) -> str:
    """Compute lowercase 64-character SHA-256 hex digest."""
    return hashlib.sha256(data).hexdigest()


def _resolve_contained_path(ingest_root: Path, rel_path: str) -> Path:
    if not rel_path or "\x00" in rel_path or "\\" in rel_path:
        raise ValueError(f"Invalid relative artifact path: {rel_path!r}")
    root_resolved = ingest_root.resolve()
    target = (root_resolved / rel_path).resolve()
    if not target.is_relative_to(root_resolved) or target == root_resolved:
        raise ValueError(f"Artifact path escapes ingest_root: {rel_path!r}")
    return target


def strip_bot_script(data: bytes) -> tuple[bytes, bool]:
    """Remove one trailing bot-manager script tag; return the bytes and whether one was found."""
    stripped, count = _BOT_SCRIPT_RE.subn(b"", data, count=1)
    return stripped, count > 0


def _restore_changed_document(
    conn: psycopg.Connection[Any],
    ingest_root: Path,
    item: SourceItem,
    existing: StoredDocumentRecord,
    doc_id: str,
) -> bool:
    """Restore a missing stored file from refetched bytes that differ only by the bot script.

    The file is written to the stored path under the stored doc_id, and only when the fetched
    bytes look like the same filing as the stored row. The hash of the bytes actually written is
    recorded in documents.file_sha256 so readers can still check the file against a known hash.
    """
    if item.mime_type != "text/html" or existing.mime_type != "text/html":
        return False
    target = _resolve_contained_path(ingest_root, existing.file_path)
    if target.exists():
        return False
    stripped, found = strip_bot_script(item.raw_bytes)
    gap = existing.byte_size - len(stripped)
    if not found or gap < 0 or gap > _BOT_SCRIPT_SIZE_SLACK:
        logger.warning(
            "ingest_restore_skipped_mismatch",
            doc_id=existing.doc_id,
            accession_number=existing.accession_number,
            byte_size_stored=existing.byte_size,
            byte_size_fetched=len(item.raw_bytes),
        )
        return False
    # Record the hash first: if the write fails the transaction is not committed, and a file
    # is never left on disk without its recorded hash.
    written_sha256 = compute_sha256(item.raw_bytes)
    conn.execute(
        "UPDATE ingest_docs.documents SET file_sha256 = %s WHERE doc_id = %s",
        (written_sha256, existing.doc_id),
    )
    atomic_write_bytes(target, item.raw_bytes, expected_sha256=written_sha256)
    logger.warning(
        "ingest_restored_with_changed_bytes",
        doc_id=existing.doc_id,
        accession_number=existing.accession_number,
        byte_size_stored=existing.byte_size,
        byte_size_fetched=len(item.raw_bytes),
    )
    return True


def _sanitize_quarantine_filename(raw_name: str) -> str:
    cleaned = "".join(ch for ch in raw_name if ord(ch) >= 32 and ch != "\x00")
    name = PurePosixPath(cleaned.replace("\\", "/")).name
    if name in ("", ".", ".."):
        return "payload"
    return name[:_MAX_QUARANTINE_NAME_LEN]


def artifact_relative_paths(item: SourceItem, doc_id: str) -> tuple[str, str | None]:
    """Return relative (file_path, ground_truth_path) under ingest_root for a SourceItem."""
    ext = "pdf" if item.mime_type == "application/pdf" else "html"
    rel_file_path = f"{item.relative_dir}/{doc_id}.{ext}"
    rel_truth_path = f"{item.relative_dir}/{doc_id}.truth.json" if item.truth is not None else None
    return rel_file_path, rel_truth_path


def validate_document_bytes(item: SourceItem) -> int:
    """Validate raw document bytes before storage or DB persistence and return page_count."""
    if not item.raw_bytes:
        raise ValueError("Document payload is empty")

    if item.mime_type == "application/pdf":
        if len(item.raw_bytes) > MAX_PDF_BYTES:
            raise ValueError(f"PDF payload exceeds {MAX_PDF_BYTES} byte limit")
        if not item.raw_bytes.startswith(b"%PDF-"):
            raise ValueError("Invalid PDF header: missing %PDF- magic bytes")
        try:
            doc = pymupdf.open(stream=item.raw_bytes, filetype="pdf")
        except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as exc:
            raise ValueError(f"Unreadable PDF payload: {exc}") from exc
        try:
            page_count = doc.page_count
            if page_count < 1:
                raise ValueError("PDF has zero pages")
            if page_count > MAX_PDF_PAGES:
                raise ValueError(f"PDF page count {page_count} exceeds {MAX_PDF_PAGES} limit")
            for idx in range(page_count):
                _ = doc[idx].rect
            return page_count
        except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as exc:
            raise ValueError(f"Corrupt PDF page structure: {exc}") from exc
        finally:
            doc.close()

    if item.mime_type == "text/html":
        if len(item.raw_bytes) > MAX_HTML_BYTES:
            raise ValueError(f"HTML payload exceeds {MAX_HTML_BYTES} byte limit")
        try:
            decoded = item.raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"HTML payload is not valid UTF-8: {exc}") from exc
        if not decoded.strip():
            raise ValueError("HTML payload is empty after stripping whitespace")
        return 1

    raise ValueError(f"Unsupported mime_type: {item.mime_type}")


def atomic_write_bytes(
    target_path: Path,
    data: bytes,
    *,
    expected_sha256: str | None = None,
) -> None:
    """Atomically write bytes via mkstemp and optional SHA-256 verification."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=target_path.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if expected_sha256 is not None:
            actual_sha256 = compute_sha256(tmp_path.read_bytes())
            if actual_sha256 != expected_sha256:
                raise ValueError(
                    f"SHA-256 mismatch after write for {target_path.name}: "
                    f"expected {expected_sha256}, got {actual_sha256}"
                )
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def quarantine_payload(
    ingest_root: Path,
    run_id: UUID,
    item: SourceItem,
    exc: Exception,
) -> Path:
    """Write an error sidecar to quarantine/{run_id}/{filename}.err.json for invalid payloads."""
    safe_name = _sanitize_quarantine_filename(item.filename)
    quarantine_path = _resolve_contained_path(
        ingest_root,
        f"quarantine/{run_id}/{safe_name}.err.json",
    )
    record = QuarantineRecord(
        run_id=run_id,
        source_uri=item.source_uri,
        doc_type=item.doc_type,
        mime_type=item.mime_type,
        filename=safe_name,
        error_type=type(exc).__name__,
        error_detail=str(exc),
        byte_size=len(item.raw_bytes),
        quarantined_at=datetime.now(UTC),
    )
    atomic_write_bytes(quarantine_path, record.model_dump_json(indent=2).encode("utf-8"))
    return quarantine_path


def write_document_artifacts(
    ingest_root: Path,
    item: SourceItem,
    doc_id: str,
) -> tuple[str, str | None]:
    """Write raw document bytes and optional .truth.json sidecar atomically under ingest_root."""
    rel_file_path, rel_truth_path = artifact_relative_paths(item, doc_id)
    abs_file_path = _resolve_contained_path(ingest_root, rel_file_path)

    if not abs_file_path.exists() or compute_sha256(abs_file_path.read_bytes()) != doc_id:
        atomic_write_bytes(abs_file_path, item.raw_bytes, expected_sha256=doc_id)

    if item.truth is not None and rel_truth_path is not None:
        truth = (
            item.truth
            if item.truth.doc_id == doc_id
            else item.truth.model_copy(update={"doc_id": doc_id})
        )
        abs_truth_path = _resolve_contained_path(ingest_root, rel_truth_path)
        truth_bytes = truth.model_dump_json(indent=2).encode("utf-8")
        if not abs_truth_path.exists() or abs_truth_path.read_bytes() != truth_bytes:
            atomic_write_bytes(abs_truth_path, truth_bytes)

    return rel_file_path, rel_truth_path


def insert_ingest_run(
    settings: IngestDocsSettings,
    *,
    run_id: UUID,
    doc_source: str,
    config_hash: str,
    seed: int | None,
    started_at: datetime,
) -> None:
    """Create the initial running row in ingest_docs.ingest_runs."""
    with get_connection("ingest_docs", settings=settings) as conn:
        conn.execute(
            """
            INSERT INTO ingest_docs.ingest_runs
                (run_id, doc_source, config_hash, seed, status, started_at)
            VALUES (%s, %s, %s, %s, 'running', %s)
            """,
            (run_id, doc_source, config_hash, seed, started_at),
        )
        if not conn.autocommit:
            conn.commit()


def _find_existing_document(
    conn: psycopg.Connection[Any],
    item: SourceItem,
    doc_id: str,
) -> StoredDocumentRecord | None:
    row = conn.execute(
        """
        SELECT doc_id, doc_type, mime_type, file_path, byte_size,
               page_count, locale_hint, ground_truth_path, source_uri,
               cik, accession_number, form_type, filing_date
        FROM ingest_docs.documents
        WHERE doc_id = %s
        """,
        (doc_id,),
    ).fetchone()
    if row is None and item.accession_number is not None:
        row = conn.execute(
            """
            SELECT doc_id, doc_type, mime_type, file_path, byte_size,
                   page_count, locale_hint, ground_truth_path, source_uri,
                   cik, accession_number, form_type, filing_date
            FROM ingest_docs.documents
            WHERE doc_type = %s AND accession_number = %s AND source_uri = %s
            """,
            (item.doc_type, item.accession_number, item.source_uri),
        ).fetchone()
    if row is None:
        return None
    return StoredDocumentRecord(
        doc_id=str(row[0]).strip(),
        doc_type=cast(DocType, str(row[1])),
        mime_type=cast(MimeType, str(row[2])),
        file_path=str(row[3]),
        byte_size=int(row[4]),
        page_count=int(row[5]) if row[5] is not None else 1,
        locale_hint=str(row[6]),
        ground_truth_path=str(row[7]) if row[7] is not None else None,
        source_uri=str(row[8]),
        outcome="deduplicated",
        cik=None if row[9] is None else str(row[9]),
        accession_number=None if row[10] is None else str(row[10]),
        form_type=None if row[11] is None else str(row[11]),
        filing_date=row[12],
    )


def _record_run_document(
    conn: psycopg.Connection[Any],
    *,
    run_id: UUID,
    doc_id: str,
    outcome: str,
) -> None:
    conn.execute(
        """
        INSERT INTO ingest_docs.run_documents (run_id, doc_id, outcome)
        VALUES (%s, %s, %s)
        ON CONFLICT (run_id, doc_id) DO NOTHING
        """,
        (run_id, doc_id, outcome),
    )


def store_and_persist_document(
    settings: IngestDocsSettings,
    *,
    ingest_root: Path,
    run_id: UUID,
    item: SourceItem,
    doc_id: str,
    page_count: int,
) -> StoredDocumentRecord:
    """Persist a validated document idempotently without writing duplicate artifacts to disk."""
    with get_connection("ingest_docs", settings=settings) as conn:
        existing = _find_existing_document(conn, item, doc_id)
        if existing is not None:
            if existing.doc_id == doc_id:
                # The data directory is not persisted between runners; restore missing files.
                write_document_artifacts(ingest_root, item, doc_id)
                # The file on disk is the original again, so it is checked against doc_id.
                conn.execute(
                    "UPDATE ingest_docs.documents SET file_sha256 = NULL "
                    "WHERE doc_id = %s AND file_sha256 IS NOT NULL",
                    (doc_id,),
                )
            else:
                # SEC serves different bytes on every fetch, so the hash rarely matches.
                _restore_changed_document(conn, ingest_root, item, existing, doc_id)
            _record_run_document(
                conn,
                run_id=run_id,
                doc_id=existing.doc_id,
                outcome="deduplicated",
            )
            if not conn.autocommit:
                conn.commit()
            return existing

    rel_file_path, rel_truth_path = write_document_artifacts(ingest_root, item, doc_id)
    degradation_json = (
        item.degradation_profile.model_dump_json() if item.degradation_profile is not None else None
    )

    with get_connection("ingest_docs", settings=settings) as conn:
        inserted = conn.execute(
            """
            INSERT INTO ingest_docs.documents (
                doc_id, doc_type, mime_type, file_path, byte_size, page_count,
                source_uri, locale_hint, cik, accession_number, form_type, filing_date,
                template_id, synthetic_seed, degradation_profile, ground_truth_path,
                first_seen_run_id
            ) VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s::jsonb, %s,
                %s
            )
            ON CONFLICT DO NOTHING
            RETURNING doc_id
            """,
            (
                doc_id,
                item.doc_type,
                item.mime_type,
                rel_file_path,
                len(item.raw_bytes),
                page_count,
                item.source_uri,
                item.locale_hint,
                item.cik,
                item.accession_number,
                item.form_type,
                item.filing_date,
                item.template_id,
                item.synthetic_seed,
                degradation_json,
                rel_truth_path,
                run_id,
            ),
        ).fetchone()

        if inserted is not None:
            record = StoredDocumentRecord(
                doc_id=str(inserted[0]).strip(),
                doc_type=item.doc_type,
                mime_type=item.mime_type,
                file_path=rel_file_path,
                byte_size=len(item.raw_bytes),
                page_count=page_count,
                locale_hint=item.locale_hint,
                ground_truth_path=rel_truth_path,
                source_uri=item.source_uri,
                outcome="inserted",
                cik=item.cik,
                accession_number=item.accession_number,
                form_type=item.form_type,
                filing_date=item.filing_date,
            )
        else:
            existing_after_conflict = _find_existing_document(conn, item, doc_id)
            if existing_after_conflict is None:
                raise RuntimeError(
                    f"Conflict occurred inserting document {doc_id}, but no existing row found"
                )
            if existing_after_conflict.doc_id != doc_id:
                _resolve_contained_path(ingest_root, rel_file_path).unlink(missing_ok=True)
                if rel_truth_path is not None:
                    _resolve_contained_path(ingest_root, rel_truth_path).unlink(missing_ok=True)
            record = existing_after_conflict

        _record_run_document(
            conn,
            run_id=run_id,
            doc_id=record.doc_id,
            outcome=record.outcome,
        )
        if not conn.autocommit:
            conn.commit()
        return record


def finalize_ingest_run(
    settings: IngestDocsSettings,
    *,
    run_id: UUID,
    status: RunStatus,
    docs_attempted: int,
    docs_ingested: int,
    docs_skipped_duplicate: int,
    docs_failed: int,
    error_summary: list[str] | None,
) -> None:
    """Update ingest_docs.ingest_runs with final run status and counters."""
    summary_json = json.dumps({"errors": error_summary}) if error_summary else None
    with get_connection("ingest_docs", settings=settings) as conn:
        conn.execute(
            """
            UPDATE ingest_docs.ingest_runs
            SET status = %s,
                finished_at = %s,
                docs_attempted = %s,
                docs_ingested = %s,
                docs_skipped_duplicate = %s,
                docs_failed = %s,
                error_summary = %s::jsonb
            WHERE run_id = %s
            """,
            (
                status,
                datetime.now(UTC),
                docs_attempted,
                docs_ingested,
                docs_skipped_duplicate,
                docs_failed,
                summary_json,
                run_id,
            ),
        )
        if not conn.autocommit:
            conn.commit()


def write_manifests(
    ingest_root: Path,
    manifest: IngestManifest,
) -> tuple[Path, Path | None]:
    """Write run manifest and atomically update latest.manifest.json for non-failed runs."""
    run_manifest_path = _resolve_contained_path(
        ingest_root,
        f"manifests/{manifest.run_id}.manifest.json",
    )
    payload = manifest.model_dump_json(indent=2).encode("utf-8")
    atomic_write_bytes(run_manifest_path, payload)

    if manifest.status in ("completed", "partial"):
        latest_manifest_path = _resolve_contained_path(
            ingest_root,
            "manifests/latest.manifest.json",
        )
        atomic_write_bytes(latest_manifest_path, payload)
        return run_manifest_path, latest_manifest_path
    return run_manifest_path, None


def build_manifest_document(
    *,
    doc_id: str,
    doc_type: DocType,
    mime_type: MimeType,
    rel_file_path: str,
    rel_truth_path: str | None,
    byte_size: int,
    page_count: int,
    locale_hint: str,
    source_uri: str | None,
    cik: str | None = None,
    accession_number: str | None = None,
    form_type: str | None = None,
    filing_date: date | None = None,
) -> ManifestDocument:
    """Build a ManifestDocument entry from authoritative document metadata."""
    return ManifestDocument(
        doc_id=doc_id,
        doc_type=doc_type,
        mime_type=mime_type,
        file_path=rel_file_path,
        byte_size=byte_size,
        page_count=page_count,
        locale_hint=locale_hint,
        ground_truth_path=rel_truth_path,
        source_uri=source_uri,
        cik=cik,
        accession_number=accession_number,
        form_type=form_type,
        filing_date=filing_date,
    )
