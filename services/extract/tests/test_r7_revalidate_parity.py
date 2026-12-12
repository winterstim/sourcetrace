"""Revalidation judges a stored value against the same record of the period as extraction."""

import hashlib
from collections.abc import Callable
from datetime import date
from uuid import uuid4

import pytest
from test_extract_store_and_migrations import _sample_outcome

from core_verify import (
    FieldCandidate,
    TokenCitation,
    parse_document,
    verify_extraction_with_scale_guard,
)
from extract.config import ExtractSettings
from extract.doc_types.sec_filing import SEC_FILING_DOC_TYPE
from extract.engine import record_period
from extract.models import DocumentInput, DocumentMetadata
from extract.runner import revalidate_verified
from extract.store import persist_document_extraction

_HTML = (
    b"<html><body><p>FORM 10-K ANNUAL REPORT For the fiscal year ended December 31, 2025</p>"
    b"<p>Consolidated Statements of Operations</p><p>(in millions)</p>"
    b"<table><tr><th></th><th>Year Ended December 31, 2025</th>"
    b"<th>Year Ended December 31, 2024</th></tr>"
    b"<tr><td>Total revenues</td><td>482</td><td>411</td></tr></table></body></html>"
)


def test_record_period_reads_the_period_and_the_form_of_the_record() -> None:
    doc = DocumentInput(
        doc_id="ab" * 32,
        doc_type="sec_filing",
        mime_type="text/html",
        file_path="/x.html",  # type: ignore[arg-type]
        metadata=DocumentMetadata(form_type="10-K", period_of_report=date(2025, 12, 31)),
    )
    assert record_period(doc) == (date(2025, 12, 31), "10-K")
    bare = doc.model_copy(update={"metadata": None})
    assert record_period(bare) == (None, None)


def _seed(
    settings: ExtractSettings, seed_docs: Callable[[list[DocumentInput]], None]
) -> DocumentInput:
    root = settings.ingest_root()
    root.mkdir(parents=True, exist_ok=True)
    doc_id = hashlib.sha256(_HTML).hexdigest()
    path = root / f"{doc_id}.html"
    path.write_bytes(_HTML)
    doc = DocumentInput(
        doc_id=doc_id, doc_type="sec_filing", mime_type="text/html", file_path=path.resolve()
    )
    seed_docs([doc])
    parsed = parse_document(path, doc_id, cache_dir=settings.pages_cache_dir())
    page = parsed.pages[0]
    ids = {t.text: t.token_id for t in page.tokens}
    scale = [t for t in page.tokens if t.text in {"(in", "millions)"}]
    report = verify_extraction_with_scale_guard(
        parsed,
        [
            FieldCandidate(
                field_path="total_revenue",
                value="482",
                value_type="currency",
                currency="USD",
                scale_factor=1_000_000,
                scale_citation=TokenCitation(
                    page_num=1,
                    token_ids=[t.token_id for t in scale],
                    source_quote=" ".join(t.text for t in scale),
                ),
                citation=TokenCitation(page_num=1, token_ids=[ids["482"]], source_quote="482"),
            )
        ],
        scale_field_paths=["total_revenue"],
        period_field_paths=["total_revenue"],
        field_labels=SEC_FILING_DOC_TYPE.field_labels(),
    )
    assert report.verified, report.rejected
    outcome = _sample_outcome(doc_id, verified=report.verified, rejected=[])
    outcome.doc_type = "sec_filing"
    outcome.schema_version = "1.0.0"
    persist_document_extraction(settings, run_id=uuid4(), outcome=outcome)
    return doc


@pytest.mark.parametrize(
    ("record_end", "demoted"), [(date(2025, 12, 31), 0), (date(2024, 12, 31), 1)]
)
def test_revalidation_passes_the_period_record_to_the_guards(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
    record_end: date,
    demoted: int,
) -> None:
    doc = _seed(clean_extract_env, seed_docs)
    with_record = doc.model_copy(
        update={"metadata": DocumentMetadata(form_type="10-K", period_of_report=record_end)}
    )
    monkeypatch.setattr("extract.runner.fetch_documents_by_ids", lambda *_a, **_k: [with_record])
    result = revalidate_verified(settings=clean_extract_env, dry_run=True)
    assert (result.values_checked, result.values_demoted) == (1, demoted)


def test_revalidation_skips_a_missing_source_file_without_failing(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
) -> None:
    doc = _seed(clean_extract_env, seed_docs)
    doc.file_path.unlink()
    result = revalidate_verified(settings=clean_extract_env, dry_run=True)
    assert (result.docs_failed, result.docs_skipped, result.docs_checked) == (0, 1, 0)
