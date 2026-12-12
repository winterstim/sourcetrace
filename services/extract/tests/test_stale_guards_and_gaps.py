import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import pymupdf
import pytest
from test_extract_store_and_migrations import (
    _rejected,
    _sample_outcome,
    _seed_one,
    _verified_vendor,
)

from core_verify import (
    GUARD_VERSION,
    FieldCandidate,
    ReasonCode,
    TokenCitation,
    parse_document,
    verify_extraction,
)
from extract.__main__ import main, run_exit_code
from extract.config import ExtractSettings
from extract.models import DocumentExtractionOutcome, DocumentInput, ExtractRunSummary
from extract.runner import revalidate_verified, run_extract
from extract.store import MISSING_REQUIRED_DETAIL, persist_document_extraction
from sourcetrace_platform.db import get_connection


def _db(settings: ExtractSettings, query: str, params: tuple[Any, ...] = ()) -> list[Any]:
    with get_connection("extract", settings=settings) as conn:
        cursor = conn.execute(query, params)
        rows = cursor.fetchall() if cursor.description is not None else []
        conn.commit()
    return rows


def _real_pdf(settings: ExtractSettings, text: str) -> tuple[Path, str]:
    page_pdf = pymupdf.open()
    page_pdf.new_page().insert_text((72, 100), text)
    raw: bytes = page_pdf.tobytes()
    page_pdf.close()
    root = settings.ingest_root()
    root.mkdir(parents=True, exist_ok=True)
    doc_id = hashlib.sha256(raw).hexdigest()
    path = root / f"{doc_id}.pdf"
    path.write_bytes(raw)
    return path, doc_id


def _seed_real_doc(
    settings: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    text: str = "Vendor Acme Corp invoice",
) -> DocumentInput:
    path, doc_id = _real_pdf(settings, text)
    doc = DocumentInput(
        doc_id=doc_id,
        doc_type="synthetic_invoice",
        mime_type="application/pdf",
        file_path=path.resolve(),
    )
    seed_docs([doc])
    return doc


def _verified_for(doc: DocumentInput, settings: ExtractSettings, word: str) -> Any:
    parsed = parse_document(doc.file_path, doc.doc_id, cache_dir=settings.pages_cache_dir())
    token = next(t for t in parsed.pages[0].tokens if t.text == word)
    report = verify_extraction(
        parsed,
        [
            FieldCandidate(
                field_path="vendor_name",
                value=word,
                value_type="string",
                citation=TokenCitation(page_num=1, token_ids=[token.token_id], source_quote=word),
            )
        ],
    )
    assert report.verified, report.rejected
    return report.verified[0]


def _no_extract(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    called: list[str] = []

    def fake(doc: DocumentInput, **_: object) -> DocumentExtractionOutcome:
        called.append(doc.doc_id)
        raise AssertionError("no model call expected")

    monkeypatch.setattr("extract.runner.extract_document", fake)
    return called


def _completed_run(
    settings: ExtractSettings, doc: DocumentInput, word: str = "Acme", guard: str | None = None
) -> None:
    outcome = _sample_outcome(
        doc.doc_id, verified=[_verified_for(doc, settings, word)], rejected=[]
    )
    outcome.status = "completed"
    persist_document_extraction(settings, run_id=uuid4(), outcome=outcome)
    if guard != GUARD_VERSION:
        _db(
            settings,
            "UPDATE extract.extraction_runs SET guard_version = %s",
            (guard,),
        )
        _db(settings, "UPDATE extract.verified_extractions SET guard_version = %s", (guard,))


# --- HIGH 1: skipped documents still get their page images ---------------------------------


def test_skipped_document_without_page_images_is_rendered_not_extracted(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = _seed_real_doc(clean_extract_env, seed_docs)
    _completed_run(clean_extract_env, doc, guard=GUARD_VERSION)
    image = clean_extract_env.artifacts_pages_dir() / f"{doc.doc_id}_p1.png"
    assert not image.exists()
    called = _no_extract(monkeypatch)

    summary = run_extract(doc_ids=[doc.doc_id], settings=clean_extract_env)

    assert called == []
    assert (summary.docs_attempted, summary.docs_skipped, summary.docs_rendered) == (0, 1, 1)
    assert image.is_file()


def test_skipped_document_with_images_present_is_not_parsed_again(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = _seed_real_doc(clean_extract_env, seed_docs)
    _completed_run(clean_extract_env, doc, guard=GUARD_VERSION)
    image = clean_extract_env.artifacts_pages_dir() / f"{doc.doc_id}_p1.png"
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(b"png")
    _no_extract(monkeypatch)

    def boom(*_: object, **__: object) -> None:
        raise AssertionError("no render expected")

    monkeypatch.setattr("extract.runner._render_pages_only", boom)
    summary = run_extract(doc_ids=[doc.doc_id], settings=clean_extract_env)
    assert (summary.docs_skipped, summary.docs_rendered) == (1, 0)


def test_document_that_cannot_be_rendered_is_extracted_instead_of_skipped(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = _seed_real_doc(clean_extract_env, seed_docs)
    _completed_run(clean_extract_env, doc, guard=GUARD_VERSION)
    doc.file_path.unlink()
    seen: list[str] = []

    def fake(d: DocumentInput, **_: object) -> DocumentExtractionOutcome:
        seen.append(d.doc_id)
        return _sample_outcome(d.doc_id, verified=[_verified_vendor()], rejected=[])

    monkeypatch.setattr("extract.runner.extract_document", fake)
    run_extract(doc_ids=[doc.doc_id], settings=clean_extract_env)
    assert seen == [doc.doc_id]


# --- HIGH 2: guard version in the skip key, stale verified values --------------------------


@pytest.mark.parametrize("old_guard", [None, "2020.01.01-0"])
def test_a_guard_change_re_extracts_completed_documents(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
    old_guard: str | None,
) -> None:
    doc = _seed_real_doc(clean_extract_env, seed_docs)
    _completed_run(clean_extract_env, doc, guard=old_guard)
    seen: list[str] = []

    def fake(d: DocumentInput, **_: object) -> DocumentExtractionOutcome:
        seen.append(d.doc_id)
        return _sample_outcome(d.doc_id, verified=[_verified_vendor()], rejected=[])

    monkeypatch.setattr("extract.runner.extract_document", fake)
    summary = run_extract(doc_ids=[doc.doc_id], settings=clean_extract_env)
    assert seen == [doc.doc_id]
    assert summary.docs_skipped == 0
    rows = _db(clean_extract_env, "SELECT DISTINCT guard_version FROM extract.extraction_runs")
    assert (GUARD_VERSION,) in rows


def _seed_verified_vendor(
    settings: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
    name: bytes,
    guard: str | None,
) -> str:
    doc_id = _seed_one(settings, seed_docs, tmp_path, name)
    persist_document_extraction(
        settings,
        run_id=uuid4(),
        outcome=_sample_outcome(doc_id, verified=[_verified_vendor()], rejected=[]),
    )
    _db(settings, "UPDATE extract.verified_extractions SET guard_version = %s", (guard,))
    return doc_id


def _rerun(
    settings: ExtractSettings,
    doc_id: str,
    code: ReasonCode,
    *,
    detail: str = "detail",
    force: bool = False,
) -> None:
    rejected = _rejected("vendor_name", "Zed", code)
    rejected.reason_detail = detail
    persist_document_extraction(
        settings,
        run_id=uuid4(),
        outcome=_sample_outcome(doc_id, verified=[], rejected=[rejected]),
        force=force,
    )


def _state(settings: ExtractSettings) -> tuple[list[str], list[tuple[str, str]]]:
    verified = [r[0] for r in _db(settings, "SELECT field_path FROM extract.verified_extractions")]
    queued = [
        (r[0], r[1])
        for r in _db(settings, "SELECT field_path, reason_code FROM extract.review_queue")
    ]
    return verified, queued


@pytest.mark.parametrize(
    "code", [ReasonCode.VALUE_MISMATCH, ReasonCode.SCALE_UNVERIFIED, ReasonCode.TOKEN_MISMATCH]
)
def test_value_verified_under_old_guards_is_demoted_when_new_guards_reject_it(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
    code: ReasonCode,
) -> None:
    doc_id = _seed_verified_vendor(
        clean_extract_env, seed_docs, tmp_path, b"stale-" + code.value.encode(), guard="old"
    )
    _rerun(clean_extract_env, doc_id, code)
    verified, queued = _state(clean_extract_env)
    assert verified == []
    assert queued == [("vendor_name", code.value)]
    assert _db(clean_extract_env, "SELECT COUNT(*) FROM extract.citations") == [(0,)]


def test_value_verified_under_the_current_guards_survives_a_rejecting_rerun(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    doc_id = _seed_verified_vendor(
        clean_extract_env, seed_docs, tmp_path, b"fresh", guard=GUARD_VERSION
    )
    _rerun(clean_extract_env, doc_id, ReasonCode.VALUE_MISMATCH)
    assert _state(clean_extract_env) == (["vendor_name"], [])


def test_force_demotes_even_a_value_verified_under_the_current_guards(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    doc_id = _seed_verified_vendor(
        clean_extract_env, seed_docs, tmp_path, b"forced", guard=GUARD_VERSION
    )
    _rerun(clean_extract_env, doc_id, ReasonCode.VALUE_MISMATCH, force=True)
    assert _state(clean_extract_env) == ([], [("vendor_name", "VALUE_MISMATCH")])


def test_a_chunk_conflict_demotes_a_stale_value(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    doc_id = _seed_verified_vendor(clean_extract_env, seed_docs, tmp_path, b"conflict", guard="old")
    _rerun(
        clean_extract_env,
        doc_id,
        ReasonCode.SCHEMA_INVALID,
        detail="Conflicting verified values across chunks: 'A' and 'B'",
    )
    assert _state(clean_extract_env) == ([], [("vendor_name", "SCHEMA_INVALID")])


@pytest.mark.parametrize(
    "code", [ReasonCode.LLM_ERROR, ReasonCode.LLM_REFUSED, ReasonCode.NO_CITATION]
)
def test_model_side_failures_never_demote_even_with_force(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
    code: ReasonCode,
) -> None:
    doc_id = _seed_verified_vendor(
        clean_extract_env, seed_docs, tmp_path, b"keep-" + code.value.encode(), guard="old"
    )
    _rerun(clean_extract_env, doc_id, code, force=True)
    verified, _queued = _state(clean_extract_env)
    assert verified == ["vendor_name"]


# --- revalidate: deterministic re-check, no model ------------------------------------------


def test_revalidate_demotes_values_the_current_guards_reject_and_stamps_the_rest(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
) -> None:
    doc = _seed_real_doc(clean_extract_env, seed_docs)
    _completed_run(clean_extract_env, doc, guard="old")

    dry = revalidate_verified(settings=clean_extract_env, dry_run=True)
    assert (dry.values_checked, dry.values_kept, dry.values_demoted) == (1, 1, 0)
    assert _db(clean_extract_env, "SELECT guard_version FROM extract.verified_extractions") == [
        ("old",)
    ]

    kept = revalidate_verified(settings=clean_extract_env)
    assert (kept.values_kept, kept.values_demoted) == (1, 0)
    assert _db(clean_extract_env, "SELECT guard_version FROM extract.verified_extractions") == [
        (GUARD_VERSION,)
    ]

    # The stored value no longer matches the words it cites: a guard must reject it.
    _db(clean_extract_env, "UPDATE extract.verified_extractions SET value_raw = 'Zebra'")
    dry = revalidate_verified(settings=clean_extract_env, dry_run=True)
    assert dry.values_demoted == 1
    assert _state(clean_extract_env)[0] == ["vendor_name"]

    result = revalidate_verified(settings=clean_extract_env)
    assert result.values_demoted == 1 and result.demoted_by_reason == {"VALUE_MISMATCH": 1}
    verified, queued = _state(clean_extract_env)
    assert verified == []
    assert queued == [("vendor_name", "VALUE_MISMATCH")]
    assert _db(clean_extract_env, "SELECT COUNT(*) FROM extract.citations") == [(0,)]


def test_revalidate_marks_a_citation_that_lost_its_tokens_stale_not_mismatched(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
) -> None:
    doc = _seed_real_doc(clean_extract_env, seed_docs)
    _completed_run(clean_extract_env, doc, guard="old")
    # A parser change renumbered the tokens: the stored ids now name other words.
    _db(clean_extract_env, "UPDATE extract.citations SET token_ids = ARRAY['p1_t0003']")
    result = revalidate_verified(settings=clean_extract_env)
    assert (result.values_stale, result.values_demoted, result.demoted_by_reason) == (1, 0, {})
    verified, queued = _state(clean_extract_env)
    assert verified == [] and queued == [("vendor_name", "CITATION_STALE")]


def test_revalidate_marks_ids_that_no_longer_exist_stale(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
) -> None:
    doc = _seed_real_doc(clean_extract_env, seed_docs)
    _completed_run(clean_extract_env, doc, guard="old")
    _db(clean_extract_env, "UPDATE extract.citations SET token_ids = ARRAY['p1_t9999']")
    result = revalidate_verified(settings=clean_extract_env, dry_run=True)
    assert (result.values_stale, result.values_demoted, result.values_kept) == (1, 0, 0)


def test_revalidate_cli_reports_and_exits_zero(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = _seed_real_doc(clean_extract_env, seed_docs)
    _completed_run(clean_extract_env, doc, guard="old")
    monkeypatch.setenv("DATABASE_URL", clean_extract_env.database_url.get_secret_value())
    assert main(["revalidate", "--doc-id", doc.doc_id, "--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["values_checked"] == 1 and payload["dry_run"] is True


# --- missing required fields are visible ---------------------------------------------------


def test_required_fields_with_no_value_and_no_review_row_get_a_review_row(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    doc_id = _seed_one(clean_extract_env, seed_docs, tmp_path, b"gaps")
    outcome = _sample_outcome(doc_id, verified=[_verified_vendor()], rejected=[])
    stored = persist_document_extraction(
        clean_extract_env, run_id=uuid4(), outcome=outcome, flag_missing_required=True
    )
    queued = {
        r[0]: r[1]
        for r in _db(
            clean_extract_env, "SELECT field_path, reason_detail FROM extract.review_queue"
        )
    }
    required = {"invoice_number", "issue_date", "total_amount", "currency"}
    assert required <= set(queued)
    assert "vendor_name" not in queued
    assert all(queued[path] == MISSING_REQUIRED_DETAIL for path in required)
    assert len(stored.review_items) == len(queued)
    row = _db(
        clean_extract_env,
        "SELECT total_fields, verified_fields, review_fields FROM extract.extraction_runs",
    )[0]
    assert row == (1 + len(queued), 1, len(queued))


def test_missing_required_rows_are_not_added_during_a_provider_outage(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    tmp_path: Path,
) -> None:
    doc_id = _seed_one(clean_extract_env, seed_docs, tmp_path, b"outage")
    outcome = _sample_outcome(doc_id, verified=[], rejected=[])
    outcome.provider_unavailable = True
    persist_document_extraction(
        clean_extract_env, run_id=uuid4(), outcome=outcome, flag_missing_required=True
    )
    assert _state(clean_extract_env) == ([], [])


# --- exit codes ----------------------------------------------------------------------------


def _summary(**kwargs: Any) -> ExtractRunSummary:
    base: dict[str, Any] = {
        "run_id": uuid4(),
        "status": "completed",
        "docs_attempted": 2,
        "docs_succeeded": 2,
        "docs_partial": 0,
        "docs_failed": 0,
        "total_fields": 0,
        "verified_fields": 0,
        "review_fields": 0,
        "refused_fields": 0,
        "ocr_pages": 0,
        "total_pages": 0,
        "token_input": 0,
        "token_output": 0,
        "cost_usd": 0,
        "duration_ms": 0,
        "verified_citation_rate": 0.0,
        "review_queue_rate": 0.0,
        "refusal_rate": 0.0,
        "ocr_page_rate": 0.0,
    }
    base.update(kwargs)
    return ExtractRunSummary(**base)


def test_exit_code_is_three_for_partial_runs_with_failures() -> None:
    assert run_exit_code(_summary()) == 0
    assert run_exit_code(_summary(status="partial", docs_partial=1, docs_succeeded=1)) == 0
    assert run_exit_code(_summary(status="partial", docs_failed=1, docs_succeeded=1)) == 3
    assert run_exit_code(_summary(status="failed", docs_failed=2, docs_succeeded=0)) == 1


def test_exit_code_is_three_when_the_provider_became_unavailable() -> None:
    outcome = _sample_outcome("a" * 64, verified=[], rejected=[])
    outcome.provider_unavailable = True
    assert run_exit_code(_summary(status="partial", document_outcomes=[outcome])) == 3


# --- revalidate keeps correctly scaled values ----------------------------------------------

_SCALED_HTML = (
    b"<html><body><p>Consolidated Statements of Operations</p>"
    b"<p>(in thousands, except per share data)</p>"
    b"<table><tr><th></th><th>Year Ended December 31, 2025</th></tr>"
    b"<tr><td>Total revenues</td><td>482,500</td></tr></table></body></html>"
)


def test_revalidate_rebuilds_the_scale_evidence_of_a_scaled_value(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
) -> None:
    root = clean_extract_env.ingest_root()
    root.mkdir(parents=True, exist_ok=True)
    doc_id = hashlib.sha256(_SCALED_HTML).hexdigest()
    path = root / f"{doc_id}.html"
    path.write_bytes(_SCALED_HTML)
    doc = DocumentInput(
        doc_id=doc_id, doc_type="sec_filing", mime_type="text/html", file_path=path.resolve()
    )
    seed_docs([doc])
    parsed = parse_document(path, doc_id, cache_dir=clean_extract_env.pages_cache_dir())
    page = parsed.pages[0]
    by_text = {t.text: t.token_id for t in page.tokens}
    scale_tokens = [t for t in page.tokens if t.text in {"(in", "thousands,"}]
    scale_ids = [t.token_id for t in scale_tokens]
    scale_quote = " ".join(t.text for t in scale_tokens)
    from core_verify import verify_extraction_with_scale_guard

    report = verify_extraction_with_scale_guard(
        parsed,
        [
            FieldCandidate(
                field_path="total_revenue",
                value="482,500",
                value_type="currency",
                currency="USD",
                scale_factor=1000,
                scale_citation=TokenCitation(
                    page_num=1, token_ids=scale_ids, source_quote=scale_quote
                ),
                citation=TokenCitation(
                    page_num=1, token_ids=[by_text["482,500"]], source_quote="482,500"
                ),
            )
        ],
        scale_field_paths=["total_revenue"],
        period_field_paths=["total_revenue"],
    )
    assert report.verified, report.rejected
    outcome = _sample_outcome(doc_id, verified=report.verified, rejected=[])
    outcome.doc_type = "sec_filing"
    outcome.schema_version = "1.0.0"
    persist_document_extraction(clean_extract_env, run_id=uuid4(), outcome=outcome)

    result = revalidate_verified(settings=clean_extract_env, dry_run=True)
    assert (result.values_checked, result.values_demoted) == (1, 0)


def test_the_breaker_failure_streak_is_reset_before_every_document(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _seed_real_doc(clean_extract_env, seed_docs, "Vendor One")
    second = _seed_real_doc(clean_extract_env, seed_docs, "Vendor Two")
    events: list[str] = []

    def fake(d: DocumentInput, **_: object) -> DocumentExtractionOutcome:
        events.append("extract")
        return _sample_outcome(d.doc_id, verified=[_verified_vendor()], rejected=[])

    monkeypatch.setattr("extract.runner.extract_document", fake)
    monkeypatch.setattr("extract.runner.reset_failure_streaks", lambda: events.append("reset"))
    run_extract(doc_ids=[first.doc_id, second.doc_id], settings=clean_extract_env)
    assert events == ["reset", "extract", "reset", "extract"]


def test_a_document_with_stale_citations_is_extracted_again_not_skipped(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = _seed_real_doc(clean_extract_env, seed_docs)
    _completed_run(clean_extract_env, doc, guard=GUARD_VERSION)
    _db(clean_extract_env, "UPDATE extract.citations SET token_ids = ARRAY['p1_t0003']")
    assert revalidate_verified(settings=clean_extract_env).values_stale == 1
    seen: list[str] = []

    def fake(d: DocumentInput, **_: object) -> DocumentExtractionOutcome:
        seen.append(d.doc_id)
        return _sample_outcome(d.doc_id, verified=[_verified_vendor()], rejected=[])

    monkeypatch.setattr("extract.runner.extract_document", fake)
    summary = run_extract(doc_ids=[doc.doc_id], settings=clean_extract_env)
    assert seen == [doc.doc_id]
    assert summary.docs_skipped == 0
