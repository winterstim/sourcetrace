import json
import os
import re
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
import respx

from core_verify import ReasonCode
from extract.__main__ import main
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
    SchemaValidationError,
    TokenUsage,
)
from sourcetrace_platform.db import get_connection

_TOKEN_RE = re.compile(r"\[(p(\d+)_t\d{4})\](\S+)")

_GOLDEN_INVOICE_1 = "45bed9bca68f0ca5389d5b5e3dae2ffd8fc490ec1c3cb26e318c0cb80f9c3829"
_GOLDEN_INVOICE_2 = "12d7e934f9caf7d503550141ec07cc6b9623b4d1a8f3dce29d6993e8b13e543b"
_GOLDEN_SEC_HTML = "71fb54cac96ce3653c11e99d297cfec7518be2b589a90c15d9d073dfd5905bd9"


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


def _build_golden_response(request: LLMRequest[ExtractionOutput]) -> ExtractionOutput:
    user_text = request.messages[1].content
    tokens = _parse_prompt_tokens(user_text)

    if _GOLDEN_INVOICE_1 in user_text:
        return ExtractionOutput(
            fields=[
                ExtractedFieldOutput(
                    field_path="vendor_name",
                    value="Jones LLC",
                    citation=_find_contiguous_tokens(tokens, "Jones LLC"),
                ),
                ExtractedFieldOutput(
                    field_path="invoice_number",
                    value="INV-2026-1005",
                    citation=_find_contiguous_tokens(tokens, "INV-2026-1005"),
                ),
                ExtractedFieldOutput(
                    field_path="issue_date",
                    value="2026-02-17",
                    citation=_find_contiguous_tokens(tokens, "02/17/2026"),
                ),
                ExtractedFieldOutput(
                    field_path="due_date",
                    value="2026-04-03",
                    citation=_find_contiguous_tokens(tokens, "04/03/2026"),
                ),
                ExtractedFieldOutput(
                    field_path="subtotal_amount",
                    value="8160.25",
                    currency="USD",
                    citation=_find_token_containing(tokens, "8,160.25"),
                ),
                ExtractedFieldOutput(
                    field_path="tax_amount",
                    value="652.82",
                    currency="USD",
                    citation=_find_token_containing(tokens, "652.82"),
                ),
                ExtractedFieldOutput(
                    field_path="total_amount",
                    value="8813.07",
                    currency="USD",
                    citation=_find_token_containing(tokens, "8,813.07"),
                ),
                ExtractedFieldOutput(
                    field_path="currency",
                    value="USD",
                    citation=_find_contiguous_tokens(tokens, "USD"),
                ),
            ]
        )

    if _GOLDEN_INVOICE_2 in user_text:
        return ExtractionOutput(
            fields=[
                ExtractedFieldOutput(
                    field_path="vendor_name",
                    value="Cook-Kelly",
                    citation=_find_contiguous_tokens(tokens, "Cook-Kelly"),
                ),
                ExtractedFieldOutput(
                    field_path="invoice_number",
                    value="INV-2026-1021",
                    citation=_find_contiguous_tokens(tokens, "INV-2026-1021"),
                ),
                ExtractedFieldOutput(
                    field_path="issue_date",
                    value="2026-07-02",
                    citation=_find_contiguous_tokens(tokens, "02/07/2026"),
                ),
                ExtractedFieldOutput(
                    field_path="due_date",
                    value="2026-07-17",
                    citation=_find_contiguous_tokens(tokens, "17/07/2026"),
                ),
                ExtractedFieldOutput(
                    field_path="subtotal_amount",
                    value="17464.25",
                    currency="GBP",
                    citation=_find_token_containing(tokens, "17,464.25", preferred_page=2),
                ),
                ExtractedFieldOutput(
                    field_path="tax_amount",
                    value="3492.85",
                    currency="GBP",
                    citation=_find_token_containing(tokens, "3,492.85", preferred_page=2),
                ),
                ExtractedFieldOutput(
                    field_path="total_amount",
                    value="20957.10",
                    currency="GBP",
                    citation=_find_token_containing(tokens, "20,957.10", preferred_page=2),
                ),
                ExtractedFieldOutput(
                    field_path="currency",
                    value="GBP",
                    citation=_find_contiguous_tokens(tokens, "GBP", preferred_page=2),
                ),
            ]
        )

    if _GOLDEN_SEC_HTML in user_text:
        return ExtractionOutput(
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
                ExtractedFieldOutput(
                    field_path="operating_income",
                    value="74125000.00",
                    currency="USD",
                    citation=_find_contiguous_tokens(tokens, "$74,125,000.00"),
                ),
                ExtractedFieldOutput(
                    field_path="cash_equivalents",
                    status="refused",
                    refusal_reason="Cash and equivalents not reported in summary table",
                    citation=None,
                ),
            ]
        )

    raise AssertionError("Unexpected document in mocked golden test")


def _select_golden_subset(
    settings: ExtractSettings,
    golden_manifest_path: Path,
    tmp_path: Path,
    doc_ids: set[str],
) -> tuple[Path, list[DocumentInput]]:
    all_docs = load_manifest_documents(golden_manifest_path, settings)
    selected = [doc for doc in all_docs if doc.doc_id in doc_ids]
    assert len(selected) == len(doc_ids)

    subset_manifest = tmp_path / "subset.manifest.json"
    subset_payload = {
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
    subset_manifest.write_text(json.dumps(subset_payload), encoding="utf-8")
    return subset_manifest, selected


def test_e2e_golden_subset_smoke_and_idempotent_rerun(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    golden_manifest_path: Path,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(repo_root)
    subset_manifest, selected_docs = _select_golden_subset(
        clean_extract_env,
        golden_manifest_path,
        tmp_path,
        {_GOLDEN_INVOICE_1, _GOLDEN_INVOICE_2, _GOLDEN_SEC_HTML},
    )
    seed_docs(selected_docs)

    def fake_call_structured(
        request: LLMRequest[ExtractionOutput],
        **kwargs: object,
    ) -> LLMResponse[ExtractionOutput]:
        parsed = _build_golden_response(request)
        return LLMResponse(
            parsed=parsed,
            raw_text=parsed.model_dump_json(),
            provider=request.provider,
            model=request.model,
            usage=TokenUsage(
                input_tokens=400,
                output_tokens=150,
                total_tokens=550,
                estimated_cost_usd=Decimal("0.000500"),
                pricing_version="2026-12",
            ),
            latency_ms=25,
            attempts=1,
            prompt_sha256="d" * 64,
        )

    monkeypatch.setattr("extract.engine.call_structured", fake_call_structured)

    summary1 = run_extract(manifest_path=subset_manifest, settings=clean_extract_env)
    assert summary1.docs_attempted == 3
    assert summary1.docs_succeeded == 2
    assert summary1.docs_partial == 1
    assert summary1.docs_failed == 0
    assert summary1.status == "partial"
    assert summary1.verified_fields == 21
    assert summary1.review_fields == 1
    assert summary1.refused_fields == 1
    assert summary1.ocr_pages >= 2
    assert summary1.cost_usd == Decimal("0.001500")

    # Verify PNG artifacts and compressed .json.gz caches exist on disk
    for doc in selected_docs:
        assert (clean_extract_env.pages_cache_dir() / f"{doc.doc_id}.json.gz").is_file()
    assert (clean_extract_env.artifacts_pages_dir() / f"{_GOLDEN_INVOICE_1}_p1.png").is_file()
    assert (clean_extract_env.artifacts_pages_dir() / f"{_GOLDEN_INVOICE_2}_p2.png").is_file()
    assert (clean_extract_env.artifacts_pages_dir() / f"{_GOLDEN_SEC_HTML}_p1.png").is_file()

    # Rerun yields identical row counts across pages, verified, citations, and review_queue
    summary2 = run_extract(manifest_path=subset_manifest, settings=clean_extract_env, force=True)
    assert summary2.verified_fields == 21
    assert summary2.review_fields == 1

    with get_connection("extract", settings=clean_extract_env) as conn:
        verified_count = conn.execute(
            "SELECT COUNT(*) FROM extract.verified_extractions"
        ).fetchone()
        citation_count = conn.execute("SELECT COUNT(*) FROM extract.citations").fetchone()
        page_count = conn.execute("SELECT COUNT(*) FROM extract.document_pages").fetchone()
        review_count = conn.execute("SELECT COUNT(*) FROM extract.review_queue").fetchone()
        pipeline_runs = conn.execute(
            "SELECT COUNT(*) FROM platform.pipeline_runs WHERE service_name = 'extract'"
        ).fetchone()
    assert verified_count == (21,)
    assert citation_count == (21,)
    assert page_count == (4,)
    assert review_count == (1,)
    assert pipeline_runs == (2,)


def test_real_llm_adapter_respx_roundtrip_writes_call_log(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    golden_manifest_path: Path,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(repo_root)
    subset_manifest, selected_docs = _select_golden_subset(
        clean_extract_env,
        golden_manifest_path,
        tmp_path,
        {_GOLDEN_SEC_HTML},
    )
    seed_docs(selected_docs)

    def _openai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        raw_content = next(item["content"] for item in body["input"] if item["role"] == "user")
        user_msg = raw_content if isinstance(raw_content, str) else raw_content[0]["text"]
        tokens = _parse_prompt_tokens(user_msg)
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
        return httpx.Response(
            200,
            json={
                "id": "resp_test_001",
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
                    "input_tokens": 300,
                    "output_tokens": 110,
                    "total_tokens": 410,
                    "input_tokens_details": {"cached_tokens": 0},
                },
            },
        )

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/responses").mock(side_effect=_openai_handler)
        summary = run_extract(manifest_path=subset_manifest, settings=clean_extract_env)
        rerun = run_extract(manifest_path=subset_manifest, settings=clean_extract_env, force=True)

    assert summary.status == "completed"
    assert rerun.run_id != summary.run_id
    assert summary.verified_fields == 4
    assert summary.token_input == 300
    assert summary.token_output == 110

    with get_connection("extract", settings=clean_extract_env) as conn:
        call_log_rows = conn.execute(
            "SELECT caller_service, status, provider FROM llm_adapter.call_log"
        ).fetchall()
    assert call_log_rows == [("extract", "ok", "openai")] * 2


def test_adversarial_verification_and_provider_error_routing(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    golden_manifest_path: Path,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(repo_root)
    subset_manifest, selected_docs = _select_golden_subset(
        clean_extract_env,
        golden_manifest_path,
        tmp_path,
        {_GOLDEN_SEC_HTML},
    )
    seed_docs(selected_docs)

    # Case 1: Mix of TOKEN_MISMATCH, NO_CITATION, VALUE_MISMATCH, SCALE_UNVERIFIED
    def fake_bad_citations(
        request: LLMRequest[ExtractionOutput],
        **kwargs: object,
    ) -> LLMResponse[ExtractionOutput]:
        tokens = _parse_prompt_tokens(request.messages[1].content)
        parsed = ExtractionOutput(
            fields=[
                ExtractedFieldOutput(
                    field_path="company_name",
                    value="Meridian Orbital Technologies Inc.",
                    citation=CitationOutput(
                        page_num=1,
                        token_ids=["p1_t9999"],
                        source_quote="Meridian Orbital Technologies Inc.",
                    ),
                ),
                ExtractedFieldOutput(
                    field_path="cik",
                    value="0000900001",
                    citation=None,
                ),
                ExtractedFieldOutput(
                    field_path="filing_date",
                    value="2026-02-24",
                    citation=_find_contiguous_tokens(tokens, "2026-02-24"),
                ),
                ExtractedFieldOutput(
                    field_path="total_revenue",
                    value="999999999.00",
                    currency="USD",
                    citation=_find_contiguous_tokens(tokens, "$482,500,000.00"),
                ),
                ExtractedFieldOutput(
                    field_path="operating_income",
                    value="74125000.00",
                    currency="USD",
                    scale_factor=1000,
                    scale_citation=None,
                    citation=_find_contiguous_tokens(tokens, "$74,125,000.00"),
                ),
            ]
        )
        return LLMResponse(
            parsed=parsed,
            raw_text=parsed.model_dump_json(),
            provider="openai",
            model="gpt-4o-mini",
            usage=TokenUsage(
                input_tokens=50,
                output_tokens=20,
                total_tokens=70,
                estimated_cost_usd=Decimal("0.000050"),
                pricing_version="2026-12",
            ),
            latency_ms=10,
            attempts=1,
            prompt_sha256="e" * 64,
        )

    monkeypatch.setattr("extract.engine.call_structured", fake_bad_citations)
    res1 = run_extract(manifest_path=subset_manifest, settings=clean_extract_env)
    assert res1.verified_fields == 1
    assert res1.review_fields == 4
    reasons = {item.field_path: item.reason_code for item in res1.document_outcomes[0].review_items}
    assert reasons == {
        "company_name": ReasonCode.TOKEN_MISMATCH,
        "cik": ReasonCode.NO_CITATION,
        "total_revenue": ReasonCode.VALUE_MISMATCH,
        "operating_income": ReasonCode.SCALE_UNVERIFIED,
    }

    # Case 2: ProviderRefusalError -> LLM_REFUSED
    def fake_refusal(*args: object, **kwargs: object) -> None:
        raise ProviderRefusalError("Safety policy refusal", input_tokens=20, output_tokens=0)

    monkeypatch.setattr("extract.engine.call_structured", fake_refusal)
    res2 = run_extract(manifest_path=subset_manifest, settings=clean_extract_env)
    assert res2.status == "partial"
    assert res2.verified_fields == 0
    assert res2.refused_fields == 6

    # Case 3: SchemaValidationError -> SCHEMA_INVALID
    def fake_schema_err(*args: object, **kwargs: object) -> None:
        raise SchemaValidationError("bad json", raw_text="{invalid")

    monkeypatch.setattr("extract.engine.call_structured", fake_schema_err)
    res3 = run_extract(manifest_path=subset_manifest, settings=clean_extract_env)
    assert res3.status == "partial"
    assert all(
        item.reason_code == ReasonCode.SCHEMA_INVALID
        for item in res3.document_outcomes[0].review_items
    )

    # Case 4: ProviderHTTPError -> LLM_ERROR and failed run
    def fake_http_err(*args: object, **kwargs: object) -> None:
        raise ProviderHTTPError("upstream 500", status_code=500, retryable=True)

    monkeypatch.setattr("extract.engine.call_structured", fake_http_err)
    res4 = run_extract(manifest_path=subset_manifest, settings=clean_extract_env)
    assert res4.status == "failed"
    assert res4.docs_failed == 1
    assert all(
        item.reason_code == ReasonCode.LLM_ERROR for item in res4.document_outcomes[0].review_items
    )


def test_cli_run_status_doc_types_and_verify(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    golden_manifest_path: Path,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(repo_root)
    subset_manifest, selected_docs = _select_golden_subset(
        clean_extract_env,
        golden_manifest_path,
        tmp_path,
        {_GOLDEN_SEC_HTML},
    )
    seed_docs(selected_docs)

    def fake_call_structured(
        request: LLMRequest[ExtractionOutput],
        **kwargs: object,
    ) -> LLMResponse[ExtractionOutput]:
        parsed = _build_golden_response(request)
        return LLMResponse(
            parsed=parsed,
            raw_text=parsed.model_dump_json(),
            provider=request.provider,
            model=request.model,
            usage=TokenUsage(
                input_tokens=100,
                output_tokens=50,
                total_tokens=150,
                estimated_cost_usd=Decimal("0.000100"),
                pricing_version="2026-12",
            ),
            latency_ms=10,
            attempts=1,
            prompt_sha256="f" * 64,
        )

    monkeypatch.setattr("extract.engine.call_structured", fake_call_structured)

    assert main(["doc-types"]) == 0
    doc_types_out = json.loads(capsys.readouterr().out)
    assert {dt["name"] for dt in doc_types_out["doc_types"]} >= {
        "sec_filing",
        "synthetic_invoice",
    }

    assert main(["run", "--manifest", str(subset_manifest)]) == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["verified_fields"] == 5
    assert run_out["refused_fields"] == 1

    assert main(["run", "--doc-id", _GOLDEN_SEC_HTML]) == 0
    doc_id_out = json.loads(capsys.readouterr().out)
    assert doc_id_out["docs_attempted"] == 1

    assert main(["status"]) == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["total_runs"] == 2
    assert status_out["verified_extractions"] == 5
    assert status_out["pending_review_items"] == 1

    # CLI verify subcommand
    candidates_file = tmp_path / "candidates.json"
    candidates_file.write_text(
        json.dumps(
            [
                {
                    "field_path": "cik",
                    "value": "0000900001",
                    "value_type": "string",
                    "status": "extracted",
                    "citation": {
                        "page_num": 1,
                        "token_ids": ["p1_t0023"],
                        "source_quote": "0000900001",
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "verify",
                "--file",
                str(selected_docs[0].file_path),
                "--doc-id",
                _GOLDEN_SEC_HTML,
                "--candidates",
                str(candidates_file),
            ]
        )
        == 0
    )
    verify_out = json.loads(capsys.readouterr().out)
    assert len(verify_out["verified"]) == 1
    assert verify_out["rejected"] == []


def test_verify_candidates_file_and_cli_work_without_database_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import hashlib

    monkeypatch.delenv("DATABASE_URL", raising=False)
    verify_data_dir = tmp_path / "verify_data"
    monkeypatch.setenv("DATA_DIR", str(verify_data_dir))
    monkeypatch.chdir(tmp_path)

    html_path = tmp_path / "filing.html"
    html_bytes = b"<html><body><p>CIK: 0000900001</p></body></html>"
    html_path.write_bytes(html_bytes)
    doc_id = hashlib.sha256(html_bytes).hexdigest()

    candidates_file = tmp_path / "candidates.json"
    candidates_file.write_text(
        json.dumps(
            [
                {
                    "field_path": "cik",
                    "value": "0000900001",
                    "value_type": "string",
                    "status": "extracted",
                    "citation": {
                        "page_num": 1,
                        "token_ids": ["p1_t0001"],
                        "source_quote": "0000900001",
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    report = verify_candidates_file(
        file_path=html_path,
        doc_id=doc_id,
        candidates_path=candidates_file,
        settings=None,
    )
    assert len(report.verified) == 1
    assert report.rejected == []
    assert (verify_data_dir / "artifacts" / "pages" / f"{doc_id}_p1.png").is_file()
    assert (verify_data_dir / "extract" / "pages" / f"{doc_id}.json.gz").is_file()

    assert (
        main(
            [
                "verify",
                "--file",
                str(html_path),
                "--doc-id",
                doc_id,
                "--candidates",
                str(candidates_file),
            ]
        )
        == 0
    )
    cli_out = json.loads(capsys.readouterr().out)
    assert len(cli_out["verified"]) == 1
    assert cli_out["rejected"] == []
