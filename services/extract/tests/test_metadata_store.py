"""Metadata-sourced values are stored with their provenance and no citation row."""

import hashlib
from collections.abc import Callable
from datetime import date
from pathlib import Path
from uuid import uuid4

from test_extract_store_and_migrations import _sample_outcome

from core_verify import VerifiedField
from extract.config import ExtractSettings
from extract.doc_types import get_doc_type
from extract.metadata import metadata_fields
from extract.models import DocumentInput, DocumentMetadata
from extract.store import fetch_documents_by_ids, persist_document_extraction
from sourcetrace_platform.db import get_connection


def _seed(
    settings: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> DocumentInput:
    path = settings.data_dir / "filing.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("<html><body>x</body></html>", encoding="utf-8")
    doc = DocumentInput(
        doc_id=hashlib.sha256(b"metadata-doc").hexdigest(),
        doc_type="sec_filing",
        mime_type="text/html",
        file_path=path,
    )
    seed_docs([doc])
    with get_connection("ingest_docs", settings=settings) as conn:
        conn.execute(
            "UPDATE ingest_docs.documents SET cik = %s, accession_number = %s, "
            "form_type = %s, filing_date = %s WHERE doc_id = %s",
            ("0000900001", "0000900001-26-000010", "10-K", date(2026, 2, 24), doc.doc_id),
        )
        conn.commit()
    return doc


def test_documents_fetched_by_id_carry_the_ingest_filing_record(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    doc = _seed(clean_extract_env, seed_docs, tmp_path)
    (fetched,) = fetch_documents_by_ids(clean_extract_env, [doc.doc_id])
    assert fetched.metadata == DocumentMetadata(
        cik="0000900001",
        accession_number="0000900001-26-000010",
        form_type="10-K",
        filing_date=date(2026, 2, 24),
    )


def test_metadata_values_are_stored_without_a_citation_and_survive_reruns(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    doc = _seed(clean_extract_env, seed_docs, tmp_path)
    (fetched,) = fetch_documents_by_ids(clean_extract_env, [doc.doc_id])
    filled, _ = metadata_fields(get_doc_type("sec_filing"), fetched.metadata)
    assert len(filled) == 2

    def persist() -> None:
        outcome = _sample_outcome(doc.doc_id, verified=list(filled), rejected=[])
        outcome.doc_type = "sec_filing"
        persist_document_extraction(clean_extract_env, run_id=uuid4(), outcome=outcome)

    persist()
    with get_connection("extract", settings=clean_extract_env) as conn:
        rows = conn.execute(
            "SELECT field_path, provenance, provenance_detail, verified_at "
            "FROM extract.verified_extractions WHERE doc_id = %s ORDER BY field_path",
            (doc.doc_id,),
        ).fetchall()
        assert [(r[0], r[1]) for r in rows] == [("cik", "metadata"), ("filing_date", "metadata")]
        assert all("SEC EDGAR metadata" in r[2] for r in rows)
        assert conn.execute("SELECT count(*) FROM extract.citations").fetchone()[0] == 0  # type: ignore[index]
        view = conn.execute(
            "SELECT field_path, citation_id, page_num FROM report.v_verified_facts "
            "WHERE doc_id = %s ORDER BY field_path",
            (doc.doc_id,),
        ).fetchall()
        assert view == [
            ("cik", None, None),
            ("filing_date", None, None),
        ]
    persist()
    with get_connection("extract", settings=clean_extract_env) as conn:
        again = conn.execute(
            "SELECT verified_at FROM extract.verified_extractions WHERE doc_id = %s "
            "ORDER BY field_path",
            (doc.doc_id,),
        ).fetchall()
    assert [r[0] for r in again] == [r[3] for r in rows]


def test_a_document_citation_replaces_metadata_provenance_cleanly(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    doc = _seed(clean_extract_env, seed_docs, tmp_path)
    (fetched,) = fetch_documents_by_ids(clean_extract_env, [doc.doc_id])
    filled, _ = metadata_fields(get_doc_type("sec_filing"), fetched.metadata)
    cik = next(f for f in filled if f.field_path == "cik")
    cited = VerifiedField(
        field_path="cik",
        value_raw="0000900001",
        value_normalized="0000900001",
        value_type="string",
        page_num=1,
        token_ids=["p1_t0003"],
        bbox_norm=(0.1, 0.1, 0.2, 0.2),
        source_quote="0000900001",
        match_method="exact",
        match_score=100.0,
    )
    for field in (cik, cited):
        outcome = _sample_outcome(doc.doc_id, verified=[field], rejected=[])
        outcome.doc_type = "sec_filing"
        persist_document_extraction(clean_extract_env, run_id=uuid4(), outcome=outcome)
    with get_connection("extract", settings=clean_extract_env) as conn:
        row = conn.execute(
            "SELECT provenance, provenance_detail FROM extract.verified_extractions "
            "WHERE doc_id = %s AND field_path = 'cik'",
            (doc.doc_id,),
        ).fetchone()
        assert row == ("document", None)
        assert conn.execute("SELECT count(*) FROM extract.citations").fetchone()[0] == 1  # type: ignore[index]


def test_citation_box_precision_is_stored(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    doc = _seed(clean_extract_env, seed_docs, tmp_path)
    cited = VerifiedField(
        field_path="cik",
        value_raw="0000900001",
        value_normalized="0000900001",
        value_type="string",
        page_num=1,
        token_ids=["p1_t0003"],
        bbox_norm=(0.1, 0.1, 0.2, 0.2),
        source_quote="0000900001",
        match_method="exact",
        match_score=100.0,
        bbox_precision="token",
    )
    outcome = _sample_outcome(doc.doc_id, verified=[cited], rejected=[])
    outcome.doc_type = "sec_filing"
    persist_document_extraction(clean_extract_env, run_id=uuid4(), outcome=outcome)
    with get_connection("extract", settings=clean_extract_env) as conn:
        stored = conn.execute("SELECT bbox_precision FROM extract.citations").fetchall()
        assert stored == [("token",)]
