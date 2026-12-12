import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest

from core_verify import (
    NormalizedNumeric,
    ReasonCode,
    RejectedField,
    TokenCitation,
    VerifiedField,
)
from extract.config import ExtractSettings
from extract.engine import extract_document
from extract.errors import DocumentPathError
from extract.models import (
    DocumentExtractionOutcome,
    DocumentInput,
    DocumentPageRecord,
    ExtractionOutput,
    ReviewQueueItem,
    reason_priority,
)
from extract.runner import run_extract
from extract.store import (
    _serialize_proposed_value,
    fetch_documents_by_ids,
    persist_document_extraction,
    query_status_report,
    resolve_document_path,
)
from llm_adapter import LLMResponse, TokenUsage
from sourcetrace_platform.db import get_connection


def _sample_outcome(
    doc_id: str,
    *,
    verified: list[VerifiedField],
    rejected: list[RejectedField],
) -> DocumentExtractionOutcome:
    now = datetime.now(UTC)
    review_items = sorted(
        [
            ReviewQueueItem(
                doc_id=doc_id,
                schema_version="1.0.0",
                field_path=rej.field_path,
                proposed_value=rej.proposed_value,
                proposed_citation=rej.proposed_citation,
                reason_code=rej.reason_code,
                reason_detail=rej.reason_detail,
                priority=reason_priority(rej.reason_code),
            )
            for rej in rejected
        ],
        key=lambda item: (item.priority, item.field_path),
    )
    status = "completed" if verified and not rejected else "partial"
    return DocumentExtractionOutcome(
        doc_id=doc_id,
        doc_type="synthetic_invoice",
        doc_run_id=uuid4(),
        schema_version="1.0.0",
        extractor_id="openai:gpt-4o-mini",
        status=status,
        total_fields=len(verified) + len(rejected),
        verified_fields=verified,
        rejected_fields=rejected,
        review_items=review_items,
        pages=[
            DocumentPageRecord(
                doc_id=doc_id,
                page_num=1,
                width_pt=612.0,
                height_pt=792.0,
                rotation_applied=0,
                ocr_used=False,
                ocr_confidence=None,
                page_text_preview="A" * 500,
                tokens_sha256="b" * 64,
                image_path=f"artifacts/pages/{doc_id}_p1.png",
            )
        ],
        ocr_pages=0,
        token_input=120,
        token_output=55,
        cost_usd=Decimal("0.000120"),
        duration_ms=45,
        started_at=now,
        finished_at=now,
    )


def _table_counts(settings: ExtractSettings) -> dict[str, int]:
    tables = (
        "extraction_runs",
        "document_pages",
        "verified_extractions",
        "citations",
        "review_queue",
    )
    with get_connection("extract", settings=settings) as conn:
        return {
            table: int(conn.execute(f"SELECT COUNT(*) FROM extract.{table}").fetchone()[0])  # type: ignore[index]
            for table in tables
        }


def test_migration_creates_extract_tables_and_enforces_constraints(
    clean_extract_env: ExtractSettings,
) -> None:
    with get_connection("extract", settings=clean_extract_env) as conn:
        rows = conn.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'extract'
            ORDER BY table_name
            """
        ).fetchall()
        assert [r[0] for r in rows] == [
            "citations",
            "document_pages",
            "extraction_runs",
            "review_queue",
            "verified_extractions",
        ]

        # Foreign key to ingest_docs.documents must reject unknown doc_id
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            conn.execute(
                """
                INSERT INTO extract.extraction_runs
                    (doc_run_id, run_id, doc_id, extractor_id, schema_version, status)
                VALUES (%s, %s, %s, 'openai:gpt-4o-mini', '1.0.0', 'running')
                """,
                (uuid4(), uuid4(), "0" * 64),
            )
        conn.rollback()


def test_persist_idempotent_rerun_and_state_transitions(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%fake\n")
    doc_id = hashlib.sha256(b"doc-transition").hexdigest()
    doc = DocumentInput(
        doc_id=doc_id,
        doc_type="synthetic_invoice",
        mime_type="application/pdf",
        file_path=pdf_path,
    )
    seed_docs([doc])

    verified_total = VerifiedField(
        field_path="total_amount",
        value_raw="100.00",
        value_normalized=NormalizedNumeric(
            amount_minor_units=10000,
            currency="USD",
            scale_factor=1,
            raw_numeric="100.00",
        ),
        value_type="currency",
        currency="USD",
        scale_factor=1,
        page_num=1,
        token_ids=["p1_t0005"],
        bbox_norm=(0.5, 0.5, 0.7, 0.55),
        source_quote="100.00",
        match_method="exact",
        match_score=100.0,
    )
    verified_vendor = VerifiedField(
        field_path="vendor_name",
        value_raw="Acme Ltd",
        value_normalized="acme ltd",
        value_type="string",
        currency=None,
        scale_factor=1,
        page_num=1,
        token_ids=["p1_t0000", "p1_t0001"],
        bbox_norm=(0.1, 0.1, 0.3, 0.15),
        source_quote="Acme Ltd",
        match_method="exact",
        match_score=100.0,
    )
    rejected_tax = RejectedField(
        field_path="tax_amount",
        proposed_value="8.00",
        proposed_citation=TokenCitation(page_num=1, token_ids=["p1_t0003"], source_quote="8.00"),
        reason_code=ReasonCode.TOKEN_MISMATCH,
        reason_detail="Token mismatch",
    )
    rejected_currency = RejectedField(
        field_path="currency",
        proposed_value=None,
        proposed_citation=None,
        reason_code=ReasonCode.LLM_REFUSED,
        reason_detail="Unreadable",
    )

    # Run 1: 2 verified, 2 rejected
    run1_id = uuid4()
    outcome1 = _sample_outcome(
        doc_id,
        verified=[verified_total, verified_vendor],
        rejected=[rejected_tax, rejected_currency],
    )
    persist_document_extraction(clean_extract_env, run_id=run1_id, outcome=outcome1)
    counts1 = _table_counts(clean_extract_env)
    assert counts1 == {
        "extraction_runs": 1,
        "document_pages": 1,
        "verified_extractions": 2,
        "citations": 2,
        "review_queue": 2,
    }

    # Verify review queue priority ordering: TOKEN_MISMATCH (3) < LLM_REFUSED (4)
    with get_connection("extract", settings=clean_extract_env) as conn:
        rq_rows = conn.execute(
            """
            SELECT field_path, reason_code, priority
            FROM extract.review_queue
            ORDER BY priority ASC, field_path ASC
            """
        ).fetchall()
        assert rq_rows == [
            ("tax_amount", "TOKEN_MISMATCH", 3),
            ("currency", "LLM_REFUSED", 4),
        ]

    # Run 2 (identical rerun): counts for pages, verified, citations, review_queue stay identical
    run2_id = uuid4()
    outcome2 = _sample_outcome(
        doc_id,
        verified=[verified_total, verified_vendor],
        rejected=[rejected_tax, rejected_currency],
    )
    persist_document_extraction(clean_extract_env, run_id=run2_id, outcome=outcome2)
    counts2 = _table_counts(clean_extract_env)
    assert counts2["extraction_runs"] == 2
    assert counts2["document_pages"] == 1
    assert counts2["verified_extractions"] == 2
    assert counts2["citations"] == 2
    assert counts2["review_queue"] == 2

    # Run 3 (transition): tax_amount becomes verified; total_amount fails this time, but its
    # earlier verified value is never deleted by a run that does not verify a different one.
    verified_tax = VerifiedField(
        field_path="tax_amount",
        value_raw="8.00",
        value_normalized=NormalizedNumeric(
            amount_minor_units=800,
            currency="USD",
            scale_factor=1,
            raw_numeric="8.00",
        ),
        value_type="currency",
        currency="USD",
        scale_factor=1,
        page_num=1,
        token_ids=["p1_t0003"],
        bbox_norm=(0.4, 0.4, 0.5, 0.45),
        source_quote="8.00",
        match_method="exact",
        match_score=100.0,
    )
    rejected_total = RejectedField(
        field_path="total_amount",
        proposed_value="999.00",
        proposed_citation=None,
        reason_code=ReasonCode.VALUE_MISMATCH,
        reason_detail="Value mismatch",
    )
    run3_id = uuid4()
    outcome3 = _sample_outcome(
        doc_id,
        verified=[verified_vendor, verified_tax],
        rejected=[rejected_total],
    )
    persist_document_extraction(clean_extract_env, run_id=run3_id, outcome=outcome3)
    counts3 = _table_counts(clean_extract_env)
    assert counts3["verified_extractions"] == 3
    assert counts3["citations"] == 3
    assert counts3["review_queue"] == 0

    with get_connection("extract", settings=clean_extract_env) as conn:
        verified_paths = [
            r[0]
            for r in conn.execute(
                "SELECT field_path FROM extract.verified_extractions ORDER BY field_path"
            ).fetchall()
        ]
        review_paths = [
            r[0]
            for r in conn.execute(
                "SELECT field_path FROM extract.review_queue ORDER BY field_path"
            ).fetchall()
        ]
    assert verified_paths == ["tax_amount", "total_amount", "vendor_name"]
    assert review_paths == []

    status = query_status_report(clean_extract_env)
    assert status.total_runs == 3
    assert status.verified_extractions == 3
    assert status.pending_review_items == 0


def test_fetch_documents_by_ids_and_path_traversal_guard(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
) -> None:
    with pytest.raises(ValueError, match="disallowed segments"):
        resolve_document_path("../../etc/passwd", clean_extract_env)
    with pytest.raises(ValueError, match="null byte"):
        resolve_document_path("foo\x00bar.pdf", clean_extract_env)

    # Seed one document in ingest_docs.documents under ingest_root
    rel_dir = clean_extract_env.ingest_root() / "synthetic" / "42"
    rel_dir.mkdir(parents=True, exist_ok=True)
    payload = b"%PDF-1.4\n%test\n"
    doc_id = hashlib.sha256(payload).hexdigest()
    target_pdf = rel_dir / f"{doc_id}.pdf"
    target_pdf.write_bytes(payload)

    doc = DocumentInput(
        doc_id=doc_id,
        doc_type="synthetic_invoice",
        mime_type="application/pdf",
        file_path=target_pdf,
        locale_hint="en_GB",
    )
    seed_docs([doc])

    fetched = fetch_documents_by_ids(clean_extract_env, [doc_id])
    assert len(fetched) == 1
    assert fetched[0].doc_id == doc_id
    assert fetched[0].file_path == target_pdf.resolve()
    assert fetched[0].locale_hint == "en_GB"

    with pytest.raises(ValueError, match="not found"):
        fetch_documents_by_ids(clean_extract_env, ["f" * 64])


def test_no_postgres_connection_held_during_llm_call(
    clean_extract_env: ExtractSettings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html_path = tmp_path / "filing.html"
    html_bytes = (
        b"<html><body>"
        b"<p>Registrant: Northwind Corp</p>"
        b"<p>CIK: 0000123456</p>"
        b"<p>Filing Date: 2026-03-15</p>"
        b"<p>Total Revenue: $50,000.00</p>"
        b"</body></html>"
    )
    html_path.write_bytes(html_bytes)
    doc_id = hashlib.sha256(html_bytes).hexdigest()

    from extract import engine as engine_mod

    def fake_call_structured(request: object, **kwargs: object) -> LLMResponse[ExtractionOutput]:
        with get_connection("extract", settings=clean_extract_env) as conn:
            active_in_txn = conn.execute(
                """
                SELECT COUNT(*)
                FROM pg_stat_activity
                WHERE datname = current_database()
                  AND pid <> pg_backend_pid()
                  AND state = 'idle in transaction'
                """
            ).fetchone()
            assert active_in_txn is not None
            assert int(active_in_txn[0]) == 0

        parsed = ExtractionOutput(fields=[])
        return LLMResponse(
            parsed=parsed,
            raw_text=parsed.model_dump_json(),
            provider="openai",
            model="gpt-4o-mini",
            usage=TokenUsage(
                input_tokens=10,
                output_tokens=5,
                total_tokens=15,
                estimated_cost_usd=Decimal("0.000010"),
                pricing_version="2026-12",
            ),
            latency_ms=5,
            attempts=1,
            prompt_sha256="c" * 64,
        )

    monkeypatch.setattr(engine_mod, "call_structured", fake_call_structured)

    outcome = extract_document(
        DocumentInput(
            doc_id=doc_id,
            doc_type="sec_filing",
            mime_type="text/html",
            file_path=html_path,
        ),
        run_id=uuid4(),
        settings=clean_extract_env,
    )
    assert outcome.doc_id == doc_id


def test_resolve_document_path_rejects_symlink_escape(tmp_path: Path) -> None:
    from pydantic import SecretStr

    settings = ExtractSettings(
        env="ci",
        database_url=SecretStr("postgres://postgres:postgres@localhost:5432/unused"),
        data_dir=tmp_path / "data",
    )
    ingest_root = settings.ingest_root()
    (ingest_root / "nested").mkdir(parents=True, exist_ok=True)
    outside_file = tmp_path / "outside_secret.pdf"
    outside_file.write_bytes(b"%PDF-1.4\n%secret\n")

    escaping_link = ingest_root / "nested" / "escape.pdf"
    escaping_link.symlink_to(outside_file)
    with pytest.raises(ValueError, match="escapes ingest_root"):
        resolve_document_path("nested/escape.pdf", settings)

    dangling_escape = ingest_root / "nested" / "dangling.pdf"
    dangling_escape.symlink_to(tmp_path / "nonexistent_outside.pdf")
    with pytest.raises(ValueError, match="escapes ingest_root"):
        resolve_document_path("nested/dangling.pdf", settings)


def test_serialize_proposed_value_rejects_non_finite_values(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    for bad in (float("nan"), float("inf"), float("-inf"), Decimal("NaN"), Decimal("Infinity")):
        with pytest.raises(ValueError):
            _serialize_proposed_value(bad)

    pdf_path = tmp_path / "nan.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%nan\n")
    doc_id = hashlib.sha256(b"nan-doc").hexdigest()
    seed_docs(
        [
            DocumentInput(
                doc_id=doc_id,
                doc_type="synthetic_invoice",
                mime_type="application/pdf",
                file_path=pdf_path,
            )
        ]
    )
    rejected_nan = RejectedField(
        field_path="total_amount",
        proposed_value=float("nan"),
        proposed_citation=None,
        reason_code=ReasonCode.VALUE_MISMATCH,
        reason_detail="NaN proposed",
    )
    outcome = _sample_outcome(doc_id, verified=[], rejected=[rejected_nan])
    with pytest.raises(ValueError):
        persist_document_extraction(clean_extract_env, run_id=uuid4(), outcome=outcome)


def test_persist_enforces_disjoint_and_deduplicated_paths_and_run_counts(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "dedup.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%dedup\n")
    doc_id = hashlib.sha256(b"dedup-doc").hexdigest()
    seed_docs(
        [
            DocumentInput(
                doc_id=doc_id,
                doc_type="synthetic_invoice",
                mime_type="application/pdf",
                file_path=pdf_path,
            )
        ]
    )

    vf_vendor = VerifiedField(
        field_path="vendor_name",
        value_raw="Acme Ltd",
        value_normalized="acme ltd",
        value_type="string",
        currency=None,
        scale_factor=1,
        page_num=1,
        token_ids=["p1_t0000"],
        bbox_norm=(0.1, 0.1, 0.2, 0.15),
        source_quote="Acme Ltd",
        match_method="exact",
        match_score=100.0,
    )
    vf_invoice = VerifiedField(
        field_path="invoice_number",
        value_raw="INV-1",
        value_normalized="inv-1",
        value_type="string",
        currency=None,
        scale_factor=1,
        page_num=1,
        token_ids=["p1_t0001"],
        bbox_norm=(0.1, 0.2, 0.2, 0.25),
        source_quote="INV-1",
        match_method="exact",
        match_score=100.0,
    )
    rej_overlap = RejectedField(
        field_path="vendor_name",
        proposed_value="Bad Acme",
        proposed_citation=None,
        reason_code=ReasonCode.SCHEMA_INVALID,
        reason_detail="Conflicting vendor_name",
    )
    outcome = _sample_outcome(
        doc_id,
        verified=[vf_vendor, vf_invoice, vf_invoice],
        rejected=[rej_overlap, rej_overlap],
    )
    run_id = uuid4()
    persist_document_extraction(clean_extract_env, run_id=run_id, outcome=outcome)

    with get_connection("extract", settings=clean_extract_env) as conn:
        run_row = conn.execute(
            """
            SELECT total_fields, verified_fields, review_fields, refused_fields
            FROM extract.extraction_runs
            WHERE run_id = %s AND doc_id = %s
            """,
            (run_id, doc_id),
        ).fetchone()
        verified_paths = [
            r[0]
            for r in conn.execute(
                "SELECT field_path FROM extract.verified_extractions WHERE doc_id = %s",
                (doc_id,),
            ).fetchall()
        ]
        review_paths = [
            r[0]
            for r in conn.execute(
                "SELECT field_path FROM extract.review_queue WHERE doc_id = %s",
                (doc_id,),
            ).fetchall()
        ]

    # Duplicate verified invoice_number moves to review_queue; overlapping vendor_name keeps review
    assert verified_paths == []
    assert sorted(review_paths) == ["invoice_number", "vendor_name"]
    assert run_row == (2, 0, 2, 0)


def _verified_vendor() -> VerifiedField:
    return VerifiedField(
        field_path="vendor_name",
        value_raw="Acme Ltd",
        value_normalized="acme ltd",
        value_type="string",
        currency=None,
        scale_factor=1,
        page_num=1,
        token_ids=["p1_t0000", "p1_t0001"],
        bbox_norm=(0.1, 0.1, 0.3, 0.15),
        source_quote="Acme Ltd",
        match_method="exact",
        match_score=100.0,
    )


def _rejected(path: str, value: str | None, code: ReasonCode) -> RejectedField:
    return RejectedField(
        field_path=path,
        proposed_value=value,
        proposed_citation=None,
        reason_code=code,
        reason_detail="detail",
    )


def _seed_one(
    settings: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
    name: bytes,
) -> str:
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%fake\n")
    doc_id = hashlib.sha256(name).hexdigest()
    seed_docs(
        [
            DocumentInput(
                doc_id=doc_id,
                doc_type="synthetic_invoice",
                mime_type="application/pdf",
                file_path=pdf_path,
            )
        ]
    )
    return doc_id


def test_provider_error_rerun_keeps_verified_rows_and_citations(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    doc_id = _seed_one(clean_extract_env, seed_docs, tmp_path, b"doc-provider-error")
    persist_document_extraction(
        clean_extract_env,
        run_id=uuid4(),
        outcome=_sample_outcome(doc_id, verified=[_verified_vendor()], rejected=[]),
    )
    failed = _sample_outcome(
        doc_id,
        verified=[],
        rejected=[
            _rejected("vendor_name", None, ReasonCode.LLM_ERROR),
            _rejected("tax_amount", None, ReasonCode.LLM_ERROR),
        ],
    )
    failed.status = "failed"
    failed.error_detail = "rate limited"
    persist_document_extraction(clean_extract_env, run_id=uuid4(), outcome=failed)

    counts = _table_counts(clean_extract_env)
    assert counts["verified_extractions"] == 1
    assert counts["citations"] == 1
    with get_connection("extract", settings=clean_extract_env) as conn:
        queued = [r[0] for r in conn.execute("SELECT field_path FROM extract.review_queue")]
    assert queued == ["tax_amount"]


def test_review_item_status_survives_identical_rerun_and_reopens_on_change(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    doc_id = _seed_one(clean_extract_env, seed_docs, tmp_path, b"doc-review-status")

    def persist(value: str) -> None:
        persist_document_extraction(
            clean_extract_env,
            run_id=uuid4(),
            outcome=_sample_outcome(
                doc_id,
                verified=[],
                rejected=[_rejected("tax_amount", value, ReasonCode.VALUE_MISMATCH)],
            ),
        )

    def row() -> tuple[str, datetime]:
        with get_connection("extract", settings=clean_extract_env) as conn:
            found = conn.execute(
                "SELECT status, created_at FROM extract.review_queue "
                "WHERE field_path = 'tax_amount'"
            ).fetchone()
        assert found is not None
        return str(found[0]), found[1]

    persist("8.00")
    with get_connection("extract", settings=clean_extract_env) as conn:
        conn.execute("UPDATE extract.review_queue SET status = 'dismissed'")
        conn.commit()
    _, created_before = row()

    persist("8.00")
    status, created_after = row()
    assert status == "dismissed"
    assert created_after == created_before

    persist("9.00")
    assert row()[0] == "pending"


def test_resolve_document_path_rejects_absolute_path_outside_roots(tmp_path: Path) -> None:
    from pydantic import SecretStr

    settings = ExtractSettings(
        env="ci",
        database_url=SecretStr("postgres://postgres:postgres@localhost:5432/unused"),
        data_dir=tmp_path / "data",
    )
    inside = settings.ingest_root() / "ok.pdf"
    inside.parent.mkdir(parents=True, exist_ok=True)
    inside.write_bytes(b"%PDF-1.4\n")
    assert resolve_document_path(str(inside), settings) == inside.resolve()

    with pytest.raises(DocumentPathError, match="outside allowed roots"):
        resolve_document_path("/etc/passwd", settings)


def test_run_extract_continues_after_database_error_on_one_document(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ingest_root = clean_extract_env.ingest_root()
    ingest_root.mkdir(parents=True, exist_ok=True)
    docs = []
    for name in ("a", "b"):
        path = ingest_root / f"{name}.pdf"
        path.write_bytes(b"%PDF-1.4\n" + name.encode())
        docs.append(
            DocumentInput(
                doc_id=hashlib.sha256(name.encode()).hexdigest(),
                doc_type="synthetic_invoice",
                mime_type="application/pdf",
                file_path=path.resolve(),
            )
        )
    seed_docs(docs)
    persisted: list[str] = []

    def fake_extract(doc: DocumentInput, **kwargs: object) -> DocumentExtractionOutcome:
        return _sample_outcome(doc.doc_id, verified=[_verified_vendor()], rejected=[])

    def fake_persist(
        settings: ExtractSettings,
        *,
        run_id: object,
        outcome: DocumentExtractionOutcome,
        **_: object,
    ) -> DocumentExtractionOutcome:
        if outcome.doc_id == docs[0].doc_id:
            raise psycopg.OperationalError("connection lost")
        persisted.append(outcome.doc_id)
        return outcome

    monkeypatch.setattr("extract.runner.extract_document", fake_extract)
    monkeypatch.setattr("extract.runner.persist_document_extraction", fake_persist)

    summary = run_extract(doc_ids=[d.doc_id for d in docs], settings=clean_extract_env)
    assert summary.docs_attempted == 2
    assert summary.docs_failed == 1
    assert persisted == [docs[1].doc_id]


def test_llm_error_rerun_never_touches_existing_review_rows(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    doc_id = _seed_one(clean_extract_env, seed_docs, tmp_path, b"doc-llm-error-review")
    persist_document_extraction(
        clean_extract_env,
        run_id=uuid4(),
        outcome=_sample_outcome(
            doc_id,
            verified=[],
            rejected=[_rejected("tax_amount", "8.00", ReasonCode.VALUE_MISMATCH)],
        ),
    )
    with get_connection("extract", settings=clean_extract_env) as conn:
        conn.execute("UPDATE extract.review_queue SET status = 'dismissed'")
        conn.commit()
        before = conn.execute(
            "SELECT status, reason_code, proposed_value, created_at, doc_run_id "
            "FROM extract.review_queue"
        ).fetchall()

    failed = _sample_outcome(
        doc_id,
        verified=[],
        rejected=[
            _rejected("tax_amount", None, ReasonCode.LLM_ERROR),
            _rejected("currency", None, ReasonCode.LLM_ERROR),
        ],
    )
    failed.status = "failed"
    persist_document_extraction(clean_extract_env, run_id=uuid4(), outcome=failed)

    with get_connection("extract", settings=clean_extract_env) as conn:
        rows = conn.execute(
            "SELECT field_path, status, reason_code, proposed_value, created_at, doc_run_id "
            "FROM extract.review_queue ORDER BY field_path"
        ).fetchall()
    assert [r[0] for r in rows] == ["currency", "tax_amount"]
    assert tuple(rows[1][1:]) == (before[0][0], before[0][1], before[0][2], *before[0][3:])
    assert rows[0][2] == "LLM_ERROR"


def test_run_extract_manifest_with_out_of_root_path_fails_only_that_document(
    clean_extract_env: ExtractSettings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    ingest_root = clean_extract_env.ingest_root()
    ingest_root.mkdir(parents=True, exist_ok=True)
    good = ingest_root / "good.pdf"
    good.write_bytes(b"%PDF-1.4\ngood")
    entries = []
    for name, path in (("good", str(good)), ("bad", "/etc/passwd")):
        entries.append(
            {
                "doc_id": hashlib.sha256(name.encode()).hexdigest(),
                "doc_type": "synthetic_invoice",
                "mime_type": "application/pdf",
                "file_path": path,
            }
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents": entries}), encoding="utf-8")

    def fake_extract(doc: DocumentInput, **kwargs: object) -> DocumentExtractionOutcome:
        return _sample_outcome(doc.doc_id, verified=[], rejected=[])

    monkeypatch.setattr("extract.runner.extract_document", fake_extract)
    monkeypatch.setattr("extract.runner.persist_document_extraction", lambda *a, **k: k["outcome"])

    summary = run_extract(manifest_path=manifest, settings=clean_extract_env)
    assert summary.docs_attempted == 2
    assert summary.docs_failed == 1


def test_resolve_document_path_rejects_absolute_path_under_cwd_outside_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import SecretStr

    settings = ExtractSettings(
        env="ci",
        database_url=SecretStr("postgres://postgres:postgres@localhost:5432/unused"),
        data_dir=tmp_path / "data",
    )
    cwd = tmp_path / "work"
    cwd.mkdir()
    (cwd / "doc.pdf").write_bytes(b"%PDF-1.4\n")
    monkeypatch.chdir(cwd)
    with pytest.raises(DocumentPathError):
        resolve_document_path(str(cwd / "doc.pdf"), settings)


def _seed_html_document(
    settings: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    *,
    original: bytes,
    on_disk: bytes,
    file_sha256: str | None,
) -> DocumentInput:
    doc_id = hashlib.sha256(original).hexdigest()
    target = settings.ingest_root() / "edgar" / f"{doc_id}.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(on_disk)
    seed_docs(
        [
            DocumentInput(
                doc_id=doc_id,
                doc_type="sec_filing",
                mime_type="text/html",
                file_path=target,
            )
        ]
    )
    if file_sha256 is not None:
        with get_connection("ingest_docs", settings=settings) as conn:
            conn.execute(
                "UPDATE ingest_docs.documents SET file_sha256 = %s WHERE doc_id = %s",
                (file_sha256, doc_id),
            )
            conn.commit()
    (fetched,) = fetch_documents_by_ids(settings, [doc_id])
    return fetched


def _parse(settings: ExtractSettings, doc: DocumentInput, tmp_path: Path) -> object:
    from extract.engine import parse_verified_document

    return parse_verified_document(
        doc.file_path,
        doc.doc_id,
        render_png_dir=tmp_path / "images",
        cache_dir=tmp_path / "cache",
        expected_sha256=doc.expected_file_sha256,
    )


_ORIGINAL_HTML = b"<html><body><p>Revenue 1,234</p><script src='/a'></script></body></html>"
_RESTORED_HTML = b"<html><body><p>Revenue 1,234</p><script src='/b'></script></body></html>"


def test_migration_adds_nullable_file_sha256_with_format_check(
    clean_extract_env: ExtractSettings,
) -> None:
    with get_connection("ingest_docs", settings=clean_extract_env) as conn:
        row = conn.execute(
            "SELECT data_type, is_nullable FROM information_schema.columns "
            "WHERE table_schema = 'ingest_docs' AND table_name = 'documents' "
            "AND column_name = 'file_sha256'"
        ).fetchone()
    assert row == ("text", "YES")


def test_extract_accepts_restored_file_matching_recorded_hash(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    restored_hash = hashlib.sha256(_RESTORED_HTML).hexdigest()
    doc = _seed_html_document(
        clean_extract_env,
        seed_docs,
        original=_ORIGINAL_HTML,
        on_disk=_RESTORED_HTML,
        file_sha256=restored_hash,
    )
    assert doc.file_sha256 == restored_hash
    assert doc.doc_id == hashlib.sha256(_ORIGINAL_HTML).hexdigest()
    assert _parse(clean_extract_env, doc, tmp_path) is not None


def test_extract_rejects_file_matching_neither_doc_id_nor_recorded_hash(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    from extract.errors import DocumentIntegrityError

    doc = _seed_html_document(
        clean_extract_env,
        seed_docs,
        original=_ORIGINAL_HTML,
        on_disk=b"<html><body><p>Revenue 9,999</p></body></html>",
        file_sha256=hashlib.sha256(_RESTORED_HTML).hexdigest(),
    )
    with pytest.raises(DocumentIntegrityError, match="does not match doc_id"):
        _parse(clean_extract_env, doc, tmp_path)


def test_recorded_hash_replaces_doc_id_as_the_expected_hash(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    from extract.errors import DocumentIntegrityError

    # The original bytes are on disk but the row says the file was restored: the recorded
    # hash is the one that counts, so this is a mismatch.
    doc = _seed_html_document(
        clean_extract_env,
        seed_docs,
        original=_ORIGINAL_HTML,
        on_disk=_ORIGINAL_HTML,
        file_sha256=hashlib.sha256(_RESTORED_HTML).hexdigest(),
    )
    with pytest.raises(DocumentIntegrityError):
        _parse(clean_extract_env, doc, tmp_path)


def test_unrestored_document_is_still_checked_against_doc_id(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    from extract.errors import DocumentIntegrityError

    good = _seed_html_document(
        clean_extract_env,
        seed_docs,
        original=_ORIGINAL_HTML,
        on_disk=_ORIGINAL_HTML,
        file_sha256=None,
    )
    assert good.file_sha256 is None
    assert good.expected_file_sha256 == good.doc_id
    assert _parse(clean_extract_env, good, tmp_path) is not None

    good.file_path.write_bytes(_RESTORED_HTML)
    with pytest.raises(DocumentIntegrityError, match="does not match doc_id"):
        _parse(clean_extract_env, good, tmp_path)


def test_manifest_documents_pick_up_the_recorded_hash_of_a_restored_file(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    from extract.runner import _resolve_documents

    restored_hash = hashlib.sha256(_RESTORED_HTML).hexdigest()
    doc = _seed_html_document(
        clean_extract_env,
        seed_docs,
        original=_ORIGINAL_HTML,
        on_disk=_RESTORED_HTML,
        file_sha256=restored_hash,
    )
    manifest = tmp_path / "manifest.json"
    entry = {
        "doc_id": doc.doc_id,
        "doc_type": "sec_filing",
        "mime_type": "text/html",
        "file_path": str(doc.file_path),
        "byte_size": len(_RESTORED_HTML),
        "page_count": 1,
    }
    manifest.write_text(
        json.dumps({"documents": [entry]}),
        encoding="utf-8",
    )
    docs, rejected = _resolve_documents(
        clean_extract_env, manifest_path=manifest, doc_ids=[], doc_type=None, limit=None
    )
    assert rejected == []
    (loaded,) = docs
    assert loaded.file_sha256 == restored_hash
    assert _parse(clean_extract_env, loaded, tmp_path) is not None
