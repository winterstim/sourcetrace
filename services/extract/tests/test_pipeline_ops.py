import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from test_chunked_extraction import (
    _RUN_ID,
    _doc,
    _honest_model,
    _install,
    _long_filing,
    _page,
    _requested,
    _settings,
)
from test_extract_store_and_migrations import (
    _rejected,
    _sample_outcome,
    _seed_one,
    _verified_vendor,
)

from core_verify import ParsedDocument, ReasonCode
from extract import engine, prompts
from extract.config import ExtractSettings
from extract.doc_types import get_doc_type
from extract.models import (
    DocumentExtractionOutcome,
    DocumentInput,
)
from extract.page_select import PageScore
from extract.runner import run_extract
from extract.store import persist_document_extraction
from llm_adapter import LLMRequest, ProviderHTTPError, ProviderUnavailableError
from sourcetrace_platform.db import get_connection

# --- stop condition and token budget -------------------------------------------------------


def test_optional_fields_are_only_chased_in_the_first_chunks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parsed = _long_filing()
    seen = _install(monkeypatch, parsed, _honest_model)
    outcome = engine.extract_document(
        _doc(), run_id=_RUN_ID, settings=_settings(tmp_path, extract_optional_field_chunks=2)
    )
    required = {f.field_path for f in get_doc_type("sec_filing").fields if f.required}
    verified = {v.field_path for v in outcome.verified_fields}
    assert required <= verified
    assert len(seen) == 2  # the third page only held an optional field
    assert "cash_equivalents" not in verified


def test_required_fields_still_trigger_later_chunks_past_the_optional_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parsed = _long_filing()
    seen = _install(monkeypatch, parsed, _honest_model)
    engine.extract_document(
        _doc(), run_id=_RUN_ID, settings=_settings(tmp_path, extract_optional_field_chunks=1)
    )
    # chunk 1 resolves the cover fields; revenue needs chunk 2; nothing more is required after.
    assert len(seen) == 2
    assert set(_requested(seen[1])) <= {f.field_path for f in get_doc_type("sec_filing").fields}


def test_relative_score_cutoff_drops_weak_pages_but_keeps_the_best() -> None:
    pages = [PageScore(1, 40.0), PageScore(2, 30.0), PageScore(3, 11.9), PageScore(4, 12.0)]
    kept = engine._apply_score_cutoff(pages, 0.3)
    assert [p.page_num for p in kept] == [1, 2, 4]
    assert engine._apply_score_cutoff(pages, 0.0) == pages
    assert engine._apply_score_cutoff([PageScore(7, 0.0)], 0.3) == [PageScore(7, 0.0)]


def test_page_selection_default_is_six_pages() -> None:
    assert ExtractSettings.model_fields["extract_max_pages_selected"].default == 6


def test_table_text_already_in_tokens_is_not_sent_twice() -> None:
    page = _page(1, ["Total", "revenues", "$482,500,000.00", "Net", "income", "$50,000,000.00"])
    dup = page.model_copy(update={"tables": [[["Total", "revenues"], ["Net", "income"]]]})
    assert prompts._format_page_tables(dup) == ""
    novel = page.model_copy(
        update={"tables": [[["Segment", "Hardware", "$1"], ["Segment", "Services", "$2"]]]}
    )
    assert "Tables on page" in prompts._format_page_tables(novel)


# --- provider outage: stop early, keep what was verified ----------------------------------


def test_provider_unavailable_stops_remaining_chunks_and_keeps_earlier_verified(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parsed = _long_filing()
    calls: list[int] = []

    def flaky(request: LLMRequest[Any], **kwargs: object) -> Any:
        calls.append(1)
        if len(calls) == 2:
            raise ProviderUnavailableError("breaker open", provider="openai", model="m")
        return _honest_model(request, **kwargs)

    _install(monkeypatch, parsed, flaky)
    outcome = engine.extract_document(_doc(), run_id=_RUN_ID, settings=_settings(tmp_path))
    assert len(calls) == 2  # the third chunk was never attempted
    assert outcome.provider_unavailable is True
    assert {"total_revenue", "operating_income"} <= {v.field_path for v in outcome.verified_fields}
    assert outcome.status == "partial"
    assert "company_name" in {i.field_path for i in outcome.review_items}


def test_whole_document_failure_in_a_later_batch_keeps_verified_earlier_batches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parsed = _long_filing(page_count=3, statements=(2, 3))
    real_build = engine.build_extraction_batches

    def two_batches(doc: ParsedDocument, spec: Any, **kwargs: Any) -> Any:
        return [
            *real_build(doc, spec, **{**kwargs, "page_nums": [1]}),
            *real_build(doc, spec, **{**kwargs, "page_nums": [2, 3]}),
        ]

    monkeypatch.setattr(engine, "build_extraction_batches", two_batches)
    n = 0

    def model(request: LLMRequest[Any], **kwargs: object) -> Any:
        nonlocal n
        n += 1
        if n == 2:
            raise ProviderHTTPError("upstream 500", status_code=500, retryable=True)
        return _honest_model(request, **kwargs)

    _install(monkeypatch, parsed, model)
    outcome = engine.extract_document(
        _doc(), run_id=_RUN_ID, settings=_settings(tmp_path, extract_chunking_enabled=False)
    )
    verified = {v.field_path for v in outcome.verified_fields}
    assert {"company_name", "cik", "filing_date"} <= verified
    assert outcome.status == "partial"
    assert any(i.reason_code == ReasonCode.LLM_ERROR for i in outcome.review_items)
    assert not {i.field_path for i in outcome.review_items} & verified


# --- store: verified facts are never lost -------------------------------------------------


def test_llm_error_outcome_still_persists_fields_verified_by_good_chunks(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    doc_id = _seed_one(clean_extract_env, seed_docs, tmp_path, b"doc-llm-error-partial")
    outcome = _sample_outcome(
        doc_id,
        verified=[_verified_vendor()],
        rejected=[_rejected("tax_amount", None, ReasonCode.LLM_ERROR)],
    )
    persist_document_extraction(clean_extract_env, run_id=uuid4(), outcome=outcome)
    with get_connection("extract", settings=clean_extract_env) as conn:
        verified = [
            r[0] for r in conn.execute("SELECT field_path FROM extract.verified_extractions")
        ]
        cites = conn.execute("SELECT COUNT(*) FROM extract.citations").fetchone()
        queued = [r[0] for r in conn.execute("SELECT field_path FROM extract.review_queue")]
    assert verified == ["vendor_name"]
    assert cites == (1,)
    assert queued == ["tax_amount"]


@pytest.mark.parametrize("code", [ReasonCode.SCHEMA_INVALID, ReasonCode.LLM_ERROR])
def test_failed_or_invalid_rerun_never_deletes_verified_rows(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
    code: ReasonCode,
) -> None:
    doc_id = _seed_one(
        clean_extract_env, seed_docs, tmp_path, b"doc-keep-verified-" + code.value.encode()
    )
    persist_document_extraction(
        clean_extract_env,
        run_id=uuid4(),
        outcome=_sample_outcome(doc_id, verified=[_verified_vendor()], rejected=[]),
    )
    bad = _sample_outcome(
        doc_id,
        verified=[],
        rejected=[_rejected("vendor_name", None, code), _rejected("tax_amount", None, code)],
    )
    bad.status = "failed"
    persist_document_extraction(clean_extract_env, run_id=uuid4(), outcome=bad)
    with get_connection("extract", settings=clean_extract_env) as conn:
        verified = [
            r[0] for r in conn.execute("SELECT field_path FROM extract.verified_extractions")
        ]
        queued = [r[0] for r in conn.execute("SELECT field_path FROM extract.review_queue")]
    assert verified == ["vendor_name"]
    assert queued == ["tax_amount"]  # no contradicting review row beside the verified value


def test_a_different_verified_value_replaces_the_old_one(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    doc_id = _seed_one(clean_extract_env, seed_docs, tmp_path, b"doc-replace-verified")
    persist_document_extraction(
        clean_extract_env,
        run_id=uuid4(),
        outcome=_sample_outcome(doc_id, verified=[_verified_vendor()], rejected=[]),
    )
    changed = _verified_vendor().model_copy(
        update={
            "value_raw": "Acme GmbH",
            "value_normalized": "acme gmbh",
            "source_quote": "Acme GmbH",
        }
    )
    persist_document_extraction(
        clean_extract_env,
        run_id=uuid4(),
        outcome=_sample_outcome(doc_id, verified=[changed], rejected=[]),
    )
    with get_connection("extract", settings=clean_extract_env) as conn:
        rows = conn.execute(
            "SELECT field_path, value_raw FROM extract.verified_extractions"
        ).fetchall()
    assert rows == [("vendor_name", "Acme GmbH")]


# --- runner: skip unchanged docs, force, early stop ---------------------------------------


def _pdf_bytes(text: str) -> bytes:
    import pymupdf

    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 100), text)
    data: bytes = pdf.tobytes()
    pdf.close()
    return data


def _seed_docs_on_disk(
    settings: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    names: list[str],
) -> list[DocumentInput]:
    root = settings.ingest_root()
    root.mkdir(parents=True, exist_ok=True)
    docs = []
    for name in names:
        raw = _pdf_bytes(f"Vendor {name} invoice")
        path = root / f"{name}.pdf"
        path.write_bytes(raw)
        docs.append(
            DocumentInput(
                doc_id=hashlib.sha256(raw).hexdigest(),
                doc_type="synthetic_invoice",
                mime_type="application/pdf",
                file_path=path.resolve(),
            )
        )
    seed_docs(docs)
    return docs


def _install_fake_extract(
    monkeypatch: pytest.MonkeyPatch,
    *,
    status: Any = "completed",
    unavailable_on: set[str] | None = None,
) -> list[str]:
    called: list[str] = []

    def fake_extract(doc: DocumentInput, **kwargs: object) -> DocumentExtractionOutcome:
        called.append(doc.doc_id)
        outcome = _sample_outcome(doc.doc_id, verified=[_verified_vendor()], rejected=[])
        outcome.status = status
        outcome.provider_unavailable = doc.doc_id in (unavailable_on or set())
        if outcome.provider_unavailable:
            outcome.status = "failed"
        return outcome

    monkeypatch.setattr("extract.runner.extract_document", fake_extract)
    return called


def test_completed_documents_are_skipped_before_any_llm_call_unless_forced(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs = _seed_docs_on_disk(clean_extract_env, seed_docs, ["x1", "x2"])
    ids = [d.doc_id for d in docs]
    called = _install_fake_extract(monkeypatch)

    first = run_extract(doc_ids=ids, settings=clean_extract_env)
    assert (first.docs_attempted, first.docs_succeeded, first.docs_skipped) == (2, 2, 0)
    assert sorted(called) == sorted(ids)

    called.clear()
    second = run_extract(doc_ids=ids, settings=clean_extract_env)
    assert called == []
    assert (second.docs_attempted, second.docs_skipped, second.status) == (0, 2, "completed")

    forced = run_extract(doc_ids=ids, settings=clean_extract_env, force=True)
    assert sorted(called) == sorted(ids)
    assert forced.docs_skipped == 0

    called.clear()
    other_model = run_extract(doc_ids=ids, settings=clean_extract_env, model="gpt-other")
    assert sorted(called) == sorted(ids)  # a different extractor is not "unchanged"
    assert other_model.docs_skipped == 0


def test_partial_documents_are_retried(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs = _seed_docs_on_disk(clean_extract_env, seed_docs, ["p1"])
    called = _install_fake_extract(monkeypatch, status="partial")
    run_extract(doc_ids=[docs[0].doc_id], settings=clean_extract_env)
    run_extract(doc_ids=[docs[0].doc_id], settings=clean_extract_env)
    assert called == [docs[0].doc_id, docs[0].doc_id]


def test_provider_unavailable_stops_the_remaining_documents(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs = _seed_docs_on_disk(clean_extract_env, seed_docs, ["d1", "d2", "d3"])
    ids = [d.doc_id for d in docs]
    called = _install_fake_extract(monkeypatch, unavailable_on={ids[0]})
    summary = run_extract(doc_ids=ids, settings=clean_extract_env)
    assert called == [ids[0]]
    assert summary.docs_attempted == 3
    assert summary.docs_failed == 3
    assert summary.status == "failed"


def test_cli_exposes_force_flag() -> None:
    from extract.__main__ import _build_parser

    args = _build_parser().parse_args(["run", "--latest", "--force"])
    assert args.force is True
    assert _build_parser().parse_args(["run", "--latest"]).force is False
