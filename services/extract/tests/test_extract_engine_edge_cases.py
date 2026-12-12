import hashlib
import json
import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import psycopg
import pytest
import respx

from extract.config import ExtractSettings
from extract.models import (
    CitationOutput,
    DocumentInput,
    ExtractedFieldOutput,
    ExtractionOutput,
)
from extract.runner import run_extract, verify_candidates_file
from extract.store import load_manifest_documents
from llm_adapter import (
    LLMRequest,
    LLMResponse,
    ProviderHTTPError,
    ProviderRefusalError,
    ProviderTimeoutError,
    RateLimitError,
    SchemaValidationError,
    TokenUsage,
)
from sourcetrace_platform.db import get_connection

_TOKEN_RE = re.compile(r"\[(p(\d+)_t\d{4})\](\S+)")

_GOLDEN_MULTIPAGE_OCR_INVOICE = "b384a5e47dbf5d6b79cb8779dd7e27af063ee32e65700d7bc7adc113c8d79f47"
_GOLDEN_SEC_PDF = "3e2207516a9e11214b0f04549b183f20472fe7538a51e6707ba0c49a2b410b9f"
_GOLDEN_SEC_HTML = "71fb54cac96ce3653c11e99d297cfec7518be2b589a90c15d9d073dfd5905bd9"
_GOLDEN_INVOICE_1 = "45bed9bca68f0ca5389d5b5e3dae2ffd8fc490ec1c3cb26e318c0cb80f9c3829"


def _parse_prompt_tokens(prompt_text: str) -> list[tuple[int, str, str]]:
    return [
        (int(page_num), token_id, word)
        for token_id, page_num, word in _TOKEN_RE.findall(prompt_text)
    ]


def _find_contiguous_tokens(
    prompt_tokens: list[tuple[int, str, str]],
    phrase: str,
    *,
    preferred_page: int | None = None,
) -> CitationOutput:
    words = phrase.split()
    n = len(words)
    for idx in range(len(prompt_tokens) - n + 1):
        window = prompt_tokens[idx : idx + n]
        page_nums = {p for p, _, _ in window}
        if len(page_nums) != 1:
            continue
        page_num = window[0][0]
        if preferred_page is not None and page_num != preferred_page:
            continue
        if [w for _, _, w in window] == words:
            return CitationOutput(
                page_num=page_num,
                token_ids=[tid for _, tid, _ in window],
                source_quote=phrase,
            )
    raise AssertionError(f"Phrase {phrase!r} not found in formatted prompt tokens")


def _find_token_containing(
    prompt_tokens: list[tuple[int, str, str]],
    substring: str,
    *,
    preferred_page: int | None = None,
) -> CitationOutput:
    for page_num, tid, word in prompt_tokens:
        if preferred_page is not None and page_num != preferred_page:
            continue
        if substring in word:
            return CitationOutput(page_num=page_num, token_ids=[tid], source_quote=word)
    raise AssertionError(f"Substring {substring!r} not found in formatted prompt tokens")


def _make_llm_response(
    parsed: ExtractionOutput,
    *,
    provider: str = "openai",
    model: str = "gpt-4o-mini",
) -> LLMResponse[ExtractionOutput]:
    return LLMResponse(
        parsed=parsed,
        raw_text=parsed.model_dump_json(),
        provider=provider,  # type: ignore[arg-type]
        model=model,
        usage=TokenUsage(
            input_tokens=150,
            output_tokens=60,
            total_tokens=210,
            estimated_cost_usd=Decimal("0.000150"),
            pricing_version="2026-12",
        ),
        latency_ms=15,
        attempts=1,
        prompt_sha256="a" * 64,
    )


def _select_golden_docs(
    settings: ExtractSettings,
    golden_manifest_path: Path,
    tmp_path: Path,
    doc_ids: list[str],
) -> tuple[Path, list[DocumentInput]]:
    all_docs = load_manifest_documents(golden_manifest_path, settings)
    by_id = {doc.doc_id: doc for doc in all_docs}
    selected = [by_id[doc_id] for doc_id in doc_ids]
    manifest_path = tmp_path / f"subset_{uuid4().hex[:8]}.manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "doc_id": doc.doc_id,
                        "doc_type": doc.doc_type,
                        "mime_type": doc.mime_type,
                        "file_path": os.path.relpath(doc.file_path, Path.cwd()),
                        "locale_hint": doc.locale_hint,
                    }
                    for doc in selected
                ]
            }
        ),
        encoding="utf-8",
    )
    return manifest_path, selected


def test_token_mismatch_wrong_page_and_nonexistent_tokens_route_to_review_queue(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    golden_manifest_path: Path,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(repo_root)
    manifest_path, docs = _select_golden_docs(
        clean_extract_env,
        golden_manifest_path,
        tmp_path,
        [_GOLDEN_MULTIPAGE_OCR_INVOICE],
    )
    seed_docs(docs)

    def fake_call_structured(
        request: LLMRequest[ExtractionOutput],
        **kwargs: object,
    ) -> LLMResponse[ExtractionOutput]:
        tokens = _parse_prompt_tokens(request.messages[1].content)
        page2_first_tid = next(tid for page_num, tid, _ in tokens if page_num == 2)
        parsed = ExtractionOutput(
            fields=[
                # Page-2 token ID cited on page 1 -> TOKEN_MISMATCH
                ExtractedFieldOutput(
                    field_path="vendor_name",
                    value="Miller, Garza and Carey",
                    citation=CitationOutput(
                        page_num=1,
                        token_ids=[page2_first_tid],
                        source_quote="Miller, Garza and Carey",
                    ),
                ),
                # Unknown token ID on page 1 -> TOKEN_MISMATCH
                ExtractedFieldOutput(
                    field_path="invoice_number",
                    value="INV-2026-1070",
                    citation=CitationOutput(
                        page_num=1,
                        token_ids=["p1_t9999"],
                        source_quote="INV-2026-1070",
                    ),
                ),
                # Valid page-2 token whose text mismatches source_quote -> TOKEN_MISMATCH
                ExtractedFieldOutput(
                    field_path="total_amount",
                    value="12441.87",
                    currency="USD",
                    citation=CitationOutput(
                        page_num=2,
                        token_ids=[page2_first_tid],
                        source_quote="$12,441.87",
                    ),
                ),
                # One genuinely verified field on page 2
                ExtractedFieldOutput(
                    field_path="currency",
                    value="USD",
                    citation=_find_contiguous_tokens(tokens, "USD", preferred_page=2),
                ),
            ]
        )
        return _make_llm_response(parsed)

    monkeypatch.setattr("extract.engine.call_structured", fake_call_structured)
    summary = run_extract(manifest_path=manifest_path, settings=clean_extract_env)

    assert summary.status == "partial"
    assert summary.verified_fields == 1
    assert summary.review_fields == 7

    with get_connection("extract", settings=clean_extract_env) as conn:
        verified_rows = conn.execute(
            "SELECT field_path FROM extract.verified_extractions ORDER BY field_path"
        ).fetchall()
        citation_rows = conn.execute(
            "SELECT c.page_num, ve.field_path "
            "FROM extract.citations c "
            "JOIN extract.verified_extractions ve ON ve.extraction_id = c.extraction_id"
        ).fetchall()
        rq_rows = conn.execute(
            """
            SELECT field_path, reason_code, priority, status
            FROM extract.review_queue
            WHERE field_path IN ('vendor_name', 'invoice_number', 'total_amount')
            ORDER BY field_path
            """
        ).fetchall()

    assert verified_rows == [("currency",)]
    assert citation_rows == [(2, "currency")]
    assert rq_rows == [
        ("invoice_number", "TOKEN_MISMATCH", 3, "pending"),
        ("total_amount", "TOKEN_MISMATCH", 3, "pending"),
        ("vendor_name", "TOKEN_MISMATCH", 3, "pending"),
    ]


def test_provider_errors_redact_secrets_and_preserve_batch_isolation(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    golden_manifest_path: Path,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(repo_root)
    doc_ids = [
        _GOLDEN_SEC_HTML,
        _GOLDEN_SEC_PDF,
        _GOLDEN_INVOICE_1,
        _GOLDEN_MULTIPAGE_OCR_INVOICE,
    ]
    manifest_path, docs = _select_golden_docs(
        clean_extract_env,
        golden_manifest_path,
        tmp_path,
        doc_ids,
    )
    seed_docs(docs)

    secret_api_key = "sk-secret-extract-leak-test-9999"
    secret_bearer = "Bearer supersecrettoken1234"
    secret_uri = "postgres://dbuser:supersecretpass@localhost:5432/db"

    def fake_batch_calls(
        request: LLMRequest[ExtractionOutput],
        **kwargs: object,
    ) -> LLMResponse[ExtractionOutput]:
        user_text = request.messages[1].content
        tokens = _parse_prompt_tokens(user_text)
        if _GOLDEN_SEC_HTML in user_text:
            parsed = ExtractionOutput(
                fields=[
                    ExtractedFieldOutput(
                        field_path="company_name",
                        value="Meridian Orbital Technologies Inc.",
                        citation=_find_contiguous_tokens(
                            tokens, "Meridian Orbital Technologies Inc."
                        ),
                    ),
                    ExtractedFieldOutput(
                        field_path="cik",
                        value="0000900001",
                        citation=_find_contiguous_tokens(tokens, "0000900001"),
                    ),
                    ExtractedFieldOutput(
                        field_path="filing_date",
                        value="2026-02-24",
                        citation=_find_contiguous_tokens(tokens, "2026-02-24"),
                    ),
                    ExtractedFieldOutput(
                        field_path="total_revenue",
                        value="482500000.00",
                        currency="USD",
                        citation=_find_contiguous_tokens(tokens, "$482,500,000.00"),
                    ),
                ]
            )
            return _make_llm_response(parsed)
        if _GOLDEN_SEC_PDF in user_text:
            raise ProviderRefusalError(
                f"Policy refusal with {secret_api_key}",
                input_tokens=30,
                output_tokens=0,
            )
        if _GOLDEN_INVOICE_1 in user_text:
            raise SchemaValidationError(
                f"Malformed JSON using {secret_bearer}",
                raw_text="{bad",
                input_tokens=45,
                output_tokens=12,
            )
        raise RateLimitError(f"429 throttled on {secret_uri}", retry_after_s=2.0)

    monkeypatch.setattr("extract.engine.call_structured", fake_batch_calls)
    summary = run_extract(manifest_path=manifest_path, settings=clean_extract_env)

    assert summary.docs_attempted == 4
    assert summary.docs_succeeded == 1
    assert summary.docs_partial == 2
    assert summary.docs_failed == 1
    assert summary.status == "partial"

    with get_connection("extract", settings=clean_extract_env) as conn:
        run_rows = conn.execute(
            """
            SELECT doc_id, status, total_fields, verified_fields, review_fields, refused_fields
            FROM extract.extraction_runs
            ORDER BY doc_id
            """
        ).fetchall()
        rq_details = conn.execute(
            "SELECT reason_code, reason_detail, priority FROM extract.review_queue"
        ).fetchall()
        pipeline_row = conn.execute(
            "SELECT status FROM platform.pipeline_runs WHERE run_id = %s",
            (summary.run_id,),
        ).fetchone()

    by_doc = {str(r[0]).strip(): r[1:] for r in run_rows}
    assert by_doc[_GOLDEN_SEC_HTML] == ("completed", 4, 4, 0, 0)
    assert by_doc[_GOLDEN_SEC_PDF] == ("partial", 6, 0, 6, 6)
    assert by_doc[_GOLDEN_INVOICE_1] == ("partial", 8, 0, 8, 0)
    assert by_doc[_GOLDEN_MULTIPAGE_OCR_INVOICE] == ("failed", 8, 0, 8, 0)
    assert pipeline_row == ("partial",)

    for _reason_code, detail, _prio in rq_details:
        assert secret_api_key not in detail
        assert "supersecrettoken1234" not in detail
        assert "supersecretpass" not in detail


def test_all_failed_provider_and_parse_errors_mark_pipeline_run_failed(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    golden_manifest_path: Path,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(repo_root)
    manifest_path, docs = _select_golden_docs(
        clean_extract_env,
        golden_manifest_path,
        tmp_path,
        [_GOLDEN_SEC_HTML],
    )
    seed_docs(docs)

    def fake_timeout(*args: object, **kwargs: object) -> None:
        raise ProviderTimeoutError("Request timed out after 60s")

    monkeypatch.setattr("extract.engine.call_structured", fake_timeout)
    summary_timeout = run_extract(manifest_path=manifest_path, settings=clean_extract_env)
    assert summary_timeout.status == "failed"
    assert summary_timeout.docs_failed == 1

    def fake_terminal_http(*args: object, **kwargs: object) -> None:
        raise ProviderHTTPError("400 bad request", status_code=400, retryable=False)

    monkeypatch.setattr("extract.engine.call_structured", fake_terminal_http)
    summary_http = run_extract(manifest_path=manifest_path, settings=clean_extract_env)
    assert summary_http.status == "failed"
    assert summary_http.docs_failed == 1

    # Corrupt PDF document also results in failed run without unhandled crash
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_bytes = b"%PDF-1.4\n%%corrupt-unparseable-stream"
    corrupt_pdf.write_bytes(corrupt_bytes)

    corrupt_id = hashlib.sha256(corrupt_bytes).hexdigest()
    corrupt_manifest = tmp_path / "corrupt.manifest.json"
    corrupt_manifest.write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "doc_id": corrupt_id,
                        "doc_type": "synthetic_invoice",
                        "mime_type": "application/pdf",
                        "file_path": str(corrupt_pdf),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    summary_corrupt = run_extract(manifest_path=corrupt_manifest, settings=clean_extract_env)
    assert summary_corrupt.status == "failed"
    assert summary_corrupt.docs_failed == 1

    with get_connection("extract", settings=clean_extract_env) as conn:
        statuses = conn.execute(
            """
            SELECT status
            FROM platform.pipeline_runs
            WHERE run_id = ANY(%s)
            ORDER BY started_at
            """,
            ([summary_timeout.run_id, summary_http.run_id, summary_corrupt.run_id],),
        ).fetchall()
    assert statuses == [("failed",), ("failed",), ("failed",)]


def test_postgres_connections_released_before_llm_call_via_doc_id(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    golden_manifest_path: Path,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(repo_root)
    _, docs = _select_golden_docs(
        clean_extract_env,
        golden_manifest_path,
        tmp_path,
        [_GOLDEN_SEC_HTML],
    )
    seed_docs(docs)

    active_conns = 0
    total_enters = 0
    observed_active_in_llm: list[int] = []

    @contextmanager
    def tracked_get_connection(
        service_name: str,
        *,
        dsn: str | None = None,
        settings: Any = None,
    ) -> Iterator[psycopg.Connection[Any]]:
        nonlocal active_conns, total_enters
        with get_connection(service_name, dsn=dsn, settings=settings) as conn:
            active_conns += 1
            total_enters += 1
            try:
                yield conn
            finally:
                active_conns -= 1

    monkeypatch.setattr("extract.store.get_connection", tracked_get_connection)
    monkeypatch.setattr("sourcetrace_platform.runs.get_connection", tracked_get_connection)

    def fake_call_structured(
        request: LLMRequest[ExtractionOutput],
        **kwargs: object,
    ) -> LLMResponse[ExtractionOutput]:
        observed_active_in_llm.append(active_conns)
        with get_connection("extract", settings=clean_extract_env) as check_conn:
            idle_in_txn = check_conn.execute(
                """
                SELECT COUNT(*)
                FROM pg_stat_activity
                WHERE datname = current_database()
                  AND pid <> pg_backend_pid()
                  AND state = 'idle in transaction'
                """
            ).fetchone()
            assert idle_in_txn == (0,)

        tokens = _parse_prompt_tokens(request.messages[1].content)
        parsed = ExtractionOutput(
            fields=[
                ExtractedFieldOutput(
                    field_path="company_name",
                    value="Meridian Orbital Technologies Inc.",
                    citation=_find_contiguous_tokens(tokens, "Meridian Orbital Technologies Inc."),
                ),
                ExtractedFieldOutput(
                    field_path="cik",
                    value="0000900001",
                    citation=_find_contiguous_tokens(tokens, "0000900001"),
                ),
                ExtractedFieldOutput(
                    field_path="filing_date",
                    value="2026-02-24",
                    citation=_find_contiguous_tokens(tokens, "2026-02-24"),
                ),
                ExtractedFieldOutput(
                    field_path="total_revenue",
                    value="482500000.00",
                    currency="USD",
                    citation=_find_contiguous_tokens(tokens, "$482,500,000.00"),
                ),
            ]
        )
        return _make_llm_response(parsed)

    monkeypatch.setattr("extract.engine.call_structured", fake_call_structured)

    summary = run_extract(doc_ids=[_GOLDEN_SEC_HTML], settings=clean_extract_env)
    assert summary.status == "completed"
    assert observed_active_in_llm == [0]
    assert active_conns == 0
    assert total_enters >= 4


def test_cross_run_reextraction_resolves_review_queue_without_duplicates(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    golden_manifest_path: Path,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(repo_root)
    manifest_path, docs = _select_golden_docs(
        clean_extract_env,
        golden_manifest_path,
        tmp_path,
        [_GOLDEN_SEC_PDF],
    )
    seed_docs(docs)

    def run1_call(
        request: LLMRequest[ExtractionOutput],
        **kwargs: object,
    ) -> LLMResponse[ExtractionOutput]:
        tokens = _parse_prompt_tokens(request.messages[1].content)
        parsed = ExtractionOutput(
            fields=[
                ExtractedFieldOutput(
                    field_path="company_name",
                    value="Kestrel Infrastructure Holdings Corp.",
                    citation=_find_contiguous_tokens(
                        tokens, "Kestrel Infrastructure Holdings Corp."
                    ),
                ),
                ExtractedFieldOutput(
                    field_path="cik",
                    value="0000900002",
                    citation=_find_contiguous_tokens(tokens, "0000900002"),
                ),
                ExtractedFieldOutput(
                    field_path="filing_date",
                    value="2026-05-12",
                    citation=_find_contiguous_tokens(tokens, "2026-05-12"),
                ),
                # Bad token_id -> review_queue (TOKEN_MISMATCH)
                ExtractedFieldOutput(
                    field_path="total_revenue",
                    value="128450000.00",
                    currency="USD",
                    citation=CitationOutput(
                        page_num=1,
                        token_ids=["p1_t9999"],
                        source_quote="$128,450,000.00",
                    ),
                ),
                # Refused optional field -> review_queue (LLM_REFUSED)
                ExtractedFieldOutput(
                    field_path="cash_equivalents",
                    status="refused",
                    refusal_reason="Not spotted in first pass",
                    citation=None,
                ),
            ]
        )
        return _make_llm_response(parsed)

    monkeypatch.setattr("extract.engine.call_structured", run1_call)
    res1 = run_extract(manifest_path=manifest_path, settings=clean_extract_env)
    assert res1.verified_fields == 3
    assert res1.review_fields == 2

    def run2_call(
        request: LLMRequest[ExtractionOutput],
        **kwargs: object,
    ) -> LLMResponse[ExtractionOutput]:
        tokens = _parse_prompt_tokens(request.messages[1].content)
        parsed = ExtractionOutput(
            fields=[
                ExtractedFieldOutput(
                    field_path="company_name",
                    value="Kestrel Infrastructure Holdings Corp.",
                    citation=_find_contiguous_tokens(
                        tokens, "Kestrel Infrastructure Holdings Corp."
                    ),
                ),
                ExtractedFieldOutput(
                    field_path="cik",
                    value="0000900002",
                    citation=_find_contiguous_tokens(tokens, "0000900002"),
                ),
                ExtractedFieldOutput(
                    field_path="filing_date",
                    value="2026-05-12",
                    citation=_find_contiguous_tokens(tokens, "2026-05-12"),
                ),
                ExtractedFieldOutput(
                    field_path="total_revenue",
                    value="128450000.00",
                    currency="USD",
                    citation=_find_contiguous_tokens(tokens, "$128,450,000.00"),
                ),
                ExtractedFieldOutput(
                    field_path="cash_equivalents",
                    value="34900000.00",
                    currency="USD",
                    citation=_find_contiguous_tokens(tokens, "$34,900,000.00"),
                ),
            ]
        )
        return _make_llm_response(parsed)

    monkeypatch.setattr("extract.engine.call_structured", run2_call)
    res2 = run_extract(manifest_path=manifest_path, settings=clean_extract_env)
    assert res2.status == "completed"
    assert res2.verified_fields == 5
    assert res2.review_fields == 0

    # Third identical run stays idempotent with zero duplicate rows
    res3 = run_extract(manifest_path=manifest_path, settings=clean_extract_env, force=True)
    assert res3.status == "completed"
    assert res3.verified_fields == 5

    with get_connection("extract", settings=clean_extract_env) as conn:
        verified_paths = conn.execute(
            "SELECT field_path FROM extract.verified_extractions ORDER BY field_path"
        ).fetchall()
        citation_count = conn.execute("SELECT COUNT(*) FROM extract.citations").fetchone()
        rq_count = conn.execute("SELECT COUNT(*) FROM extract.review_queue").fetchone()
        run_count = conn.execute("SELECT COUNT(*) FROM extract.extraction_runs").fetchone()

    assert verified_paths == [
        ("cash_equivalents",),
        ("cik",),
        ("company_name",),
        ("filing_date",),
        ("total_revenue",),
    ]
    assert citation_count == (5,)
    assert rq_count == (0,)
    assert run_count == (3,)


def test_multipage_rotated_ocr_pdf_and_sec_pdf_e2e_respx_and_verify_cli_helper(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    golden_manifest_path: Path,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(repo_root)
    manifest_path, docs = _select_golden_docs(
        clean_extract_env,
        golden_manifest_path,
        tmp_path,
        [_GOLDEN_MULTIPAGE_OCR_INVOICE, _GOLDEN_SEC_PDF],
    )
    seed_docs(docs)

    def _openai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        raw_content = next(item["content"] for item in body["input"] if item["role"] == "user")
        user_msg = raw_content if isinstance(raw_content, str) else raw_content[0]["text"]
        tokens = _parse_prompt_tokens(user_msg)

        if _GOLDEN_MULTIPAGE_OCR_INVOICE in user_msg:
            parsed = ExtractionOutput(
                fields=[
                    ExtractedFieldOutput(
                        field_path="vendor_name",
                        value="Miller, Garza and Carey",
                        citation=_find_contiguous_tokens(
                            tokens, "Miller, Garza and Carey", preferred_page=1
                        ),
                    ),
                    ExtractedFieldOutput(
                        field_path="invoice_number",
                        value="INV-2026-1070",
                        citation=_find_contiguous_tokens(tokens, "INV-2026-1070", preferred_page=1),
                    ),
                    ExtractedFieldOutput(
                        field_path="issue_date",
                        value="2026-02-22",
                        citation=_find_contiguous_tokens(tokens, "2026-02-22", preferred_page=1),
                    ),
                    ExtractedFieldOutput(
                        field_path="due_date",
                        value="2026-04-08",
                        citation=_find_contiguous_tokens(tokens, "2026-04-08", preferred_page=1),
                    ),
                    ExtractedFieldOutput(
                        field_path="subtotal_amount",
                        value="11520.25",
                        currency="USD",
                        citation=_find_token_containing(tokens, "11,520.25", preferred_page=2),
                    ),
                    ExtractedFieldOutput(
                        field_path="tax_amount",
                        value="921.62",
                        currency="USD",
                        citation=_find_token_containing(tokens, "921.62", preferred_page=2),
                    ),
                    ExtractedFieldOutput(
                        field_path="total_amount",
                        value="12441.87",
                        currency="USD",
                        citation=_find_token_containing(tokens, "12,441.87", preferred_page=2),
                    ),
                    ExtractedFieldOutput(
                        field_path="currency",
                        value="USD",
                        citation=_find_contiguous_tokens(tokens, "USD", preferred_page=2),
                    ),
                ]
            )
        else:
            parsed = ExtractionOutput(
                fields=[
                    ExtractedFieldOutput(
                        field_path="company_name",
                        value="Kestrel Infrastructure Holdings Corp.",
                        citation=_find_contiguous_tokens(
                            tokens, "Kestrel Infrastructure Holdings Corp."
                        ),
                    ),
                    ExtractedFieldOutput(
                        field_path="cik",
                        value="0000900002",
                        citation=_find_contiguous_tokens(tokens, "0000900002"),
                    ),
                    ExtractedFieldOutput(
                        field_path="filing_date",
                        value="2026-05-12",
                        citation=_find_contiguous_tokens(tokens, "2026-05-12"),
                    ),
                    ExtractedFieldOutput(
                        field_path="total_revenue",
                        value="128450000.00",
                        currency="USD",
                        citation=_find_contiguous_tokens(tokens, "$128,450,000.00"),
                    ),
                    ExtractedFieldOutput(
                        field_path="cash_equivalents",
                        value="34900000.00",
                        currency="USD",
                        citation=_find_contiguous_tokens(tokens, "$34,900,000.00"),
                    ),
                ]
            )

        return httpx.Response(
            200,
            json={
                "id": f"resp_{uuid4().hex[:8]}",
                "model": "gpt-4o-mini",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": parsed.model_dump_json()}],
                    }
                ],
                "usage": {
                    "input_tokens": 500,
                    "output_tokens": 180,
                    "total_tokens": 680,
                    "input_tokens_details": {"cached_tokens": 0},
                },
            },
        )

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/responses").mock(side_effect=_openai_handler)
        summary = run_extract(manifest_path=manifest_path, settings=clean_extract_env)

    assert summary.status == "completed"
    assert summary.docs_attempted == 2
    assert summary.docs_succeeded == 2
    assert summary.verified_fields == 13
    assert summary.review_fields == 0
    assert summary.ocr_pages == 2
    assert summary.total_pages == 3

    with get_connection("extract", settings=clean_extract_env) as conn:
        page_rows = conn.execute(
            """
            SELECT doc_id, page_num, rotation_applied, ocr_used, ocr_confidence
            FROM extract.document_pages
            ORDER BY doc_id, page_num
            """
        ).fetchall()
        bbox_rows = conn.execute(
            """
            SELECT c.page_num, c.bbox_norm
            FROM extract.citations c
            WHERE c.doc_id = %s
            ORDER BY c.page_num
            """,
            (_GOLDEN_MULTIPAGE_OCR_INVOICE,),
        ).fetchall()

    assert len(page_rows) == 3
    ocr_rows = [r for r in page_rows if str(r[0]).strip() == _GOLDEN_MULTIPAGE_OCR_INVOICE]
    assert [(r[1], r[2], r[3]) for r in ocr_rows] == [
        (1, 270, True),
        (2, 270, True),
    ]
    assert all(r[4] is not None and r[4] >= 60.0 for r in ocr_rows)

    for _page_num, bbox in bbox_rows:
        x0, y0, x1, y1 = bbox
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0

    # Cross-check verify_candidates_file on the 2-page rotated OCR invoice using persisted citations
    candidates_payload = [
        {
            "field_path": vf.field_path,
            "value": vf.value_raw,
            "value_type": vf.value_type,
            "currency": vf.currency,
            "status": "extracted",
            "citation": {
                "page_num": vf.page_num,
                "token_ids": vf.token_ids,
                "source_quote": vf.source_quote,
            },
        }
        for vf in summary.document_outcomes[0].verified_fields
    ]
    candidates_file = tmp_path / "ocr_candidates.json"
    candidates_file.write_text(json.dumps(candidates_payload), encoding="utf-8")
    verify_report = verify_candidates_file(
        file_path=docs[0].file_path,
        doc_id=_GOLDEN_MULTIPAGE_OCR_INVOICE,
        candidates_path=candidates_file,
        locale_hint="en_US",
        settings=clean_extract_env,
    )
    assert len(verify_report.verified) == 8
    assert verify_report.rejected == []


def test_duplicate_field_path_in_model_output_is_mutually_exclusive_and_counts_match_db(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    golden_manifest_path: Path,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(repo_root)
    manifest_path, docs = _select_golden_docs(
        clean_extract_env,
        golden_manifest_path,
        tmp_path,
        [_GOLDEN_SEC_HTML],
    )
    seed_docs(docs)

    def fake_dup_response(
        request: LLMRequest[ExtractionOutput],
        **kwargs: object,
    ) -> LLMResponse[ExtractionOutput]:
        tokens = _parse_prompt_tokens(request.messages[1].content)
        parsed = ExtractionOutput(
            fields=[
                ExtractedFieldOutput(
                    field_path="company_name",
                    value="Meridian Orbital Technologies Inc.",
                    citation=_find_contiguous_tokens(tokens, "Meridian Orbital Technologies Inc."),
                ),
                ExtractedFieldOutput(
                    field_path="company_name",
                    value="Conflicting Name",
                    citation=_find_contiguous_tokens(tokens, "Meridian Orbital Technologies Inc."),
                ),
                ExtractedFieldOutput(
                    field_path="cik",
                    value="0000900001",
                    citation=_find_contiguous_tokens(tokens, "0000900001"),
                ),
                ExtractedFieldOutput(
                    field_path="filing_date",
                    value="2026-02-24",
                    citation=_find_contiguous_tokens(tokens, "2026-02-24"),
                ),
                ExtractedFieldOutput(
                    field_path="total_revenue",
                    value="482500000.00",
                    currency="USD",
                    citation=_find_contiguous_tokens(tokens, "$482,500,000.00"),
                ),
            ]
        )
        return _make_llm_response(parsed)

    monkeypatch.setattr("extract.engine.call_structured", fake_dup_response)
    summary = run_extract(manifest_path=manifest_path, settings=clean_extract_env)
    assert summary.status == "partial"
    assert summary.verified_fields == 3
    assert summary.review_fields == 1
    assert summary.total_fields == 4

    with get_connection("extract", settings=clean_extract_env) as conn:
        run_row = conn.execute(
            """
            SELECT total_fields, verified_fields, review_fields, refused_fields
            FROM extract.extraction_runs
            WHERE run_id = %s AND doc_id = %s
            """,
            (summary.run_id, _GOLDEN_SEC_HTML),
        ).fetchone()
        verified_paths = {
            r[0]
            for r in conn.execute(
                "SELECT field_path FROM extract.verified_extractions WHERE doc_id = %s",
                (_GOLDEN_SEC_HTML,),
            ).fetchall()
        }
        review_rows = conn.execute(
            "SELECT field_path, reason_code FROM extract.review_queue WHERE doc_id = %s",
            (_GOLDEN_SEC_HTML,),
        ).fetchall()

    assert run_row == (4, 3, 1, 0)
    assert verified_paths == {"cik", "filing_date", "total_revenue"}
    assert review_rows == [("company_name", "SCHEMA_INVALID")]
    assert verified_paths.isdisjoint({r[0] for r in review_rows})


def test_non_prefixed_secret_redaction_and_2000_char_reason_detail_bound(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    golden_manifest_path: Path,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import SecretStr

    monkeypatch.chdir(repo_root)
    manifest_path, docs = _select_golden_docs(
        clean_extract_env,
        golden_manifest_path,
        tmp_path,
        [_GOLDEN_SEC_HTML],
    )
    seed_docs(docs)

    unprefixed_muse = "custom-muse-secret-token-xyz-999"
    unprefixed_model = "opaque-model-secret-abc-123"
    settings_with_secrets = clean_extract_env.model_copy(
        update={
            "muse_api_key": SecretStr(unprefixed_muse),
            "model_api_key": SecretStr(unprefixed_model),
        }
    )

    long_tail = "X" * 2400

    def fake_secret_leak_error(*args: object, **kwargs: object) -> None:
        raise ProviderHTTPError(
            f"Upstream failed with {unprefixed_muse} and {unprefixed_model}: {long_tail}",
            status_code=502,
            retryable=True,
        )

    monkeypatch.setattr("extract.engine.call_structured", fake_secret_leak_error)
    summary = run_extract(manifest_path=manifest_path, settings=settings_with_secrets)
    assert summary.status == "failed"
    assert summary.document_outcomes[0].error_detail is not None
    assert len(summary.document_outcomes[0].error_detail) == 2000
    assert unprefixed_muse not in summary.document_outcomes[0].error_detail
    assert unprefixed_model not in summary.document_outcomes[0].error_detail

    with get_connection("extract", settings=clean_extract_env) as conn:
        rq_details = conn.execute(
            "SELECT reason_detail FROM extract.review_queue WHERE doc_id = %s",
            (_GOLDEN_SEC_HTML,),
        ).fetchall()

    assert len(rq_details) == 6
    for (detail,) in rq_details:
        assert len(detail) <= 2000
        assert unprefixed_muse not in detail
        assert unprefixed_model not in detail


def test_sk_prefixed_non_standard_suffix_secret_completely_redacted(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    golden_manifest_path: Path,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import SecretStr

    monkeypatch.chdir(repo_root)
    manifest_path, docs = _select_golden_docs(
        clean_extract_env,
        golden_manifest_path,
        tmp_path,
        [_GOLDEN_SEC_HTML],
    )
    seed_docs(docs)

    custom_muse_secret = "sk-muse.prod/secret123"
    settings_with_muse_secret = clean_extract_env.model_copy(
        update={"muse_api_key": SecretStr(custom_muse_secret)}
    )

    def fake_muse_secret_leak_error(*args: object, **kwargs: object) -> None:
        raise ProviderHTTPError(
            f"Upstream failed with token {custom_muse_secret}",
            status_code=502,
            retryable=True,
        )

    monkeypatch.setattr("extract.engine.call_structured", fake_muse_secret_leak_error)
    summary = run_extract(manifest_path=manifest_path, settings=settings_with_muse_secret)
    assert summary.status == "failed"
    error_detail = summary.document_outcomes[0].error_detail
    assert error_detail is not None
    assert custom_muse_secret not in error_detail
    assert ".prod/secret123" not in error_detail
    assert "secret123" not in error_detail
    assert "***REDACTED***" in error_detail

    with get_connection("extract", settings=clean_extract_env) as conn:
        rq_details = conn.execute(
            "SELECT reason_detail FROM extract.review_queue WHERE doc_id = %s",
            (_GOLDEN_SEC_HTML,),
        ).fetchall()

    assert len(rq_details) == 6
    for (detail,) in rq_details:
        assert custom_muse_secret not in detail
        assert ".prod/secret123" not in detail
        assert "secret123" not in detail
        assert "***REDACTED***" in detail
