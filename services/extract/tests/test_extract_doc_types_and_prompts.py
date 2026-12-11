import hashlib
import itertools
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import SecretStr

from core_verify import PageToken, ParsedDocument, ParsedPage, ReasonCode
from extract import prompts as prompts_mod
from extract.config import ExtractSettings
from extract.doc_types import (
    DOC_TYPE_REGISTRY,
    DocTypeSpec,
    FieldSpec,
    UnknownDocTypeError,
    default_output_to_candidates,
    get_doc_type,
    list_doc_types,
    register_doc_type,
)
from extract.engine import extract_document
from extract.models import (
    CitationOutput,
    DocumentInput,
    ExtractedFieldOutput,
    ExtractionOutput,
)
from extract.prompts import build_extraction_messages
from llm_adapter import LLMRequest, LLMResponse, TokenUsage
from llm_adapter.drivers import prepare_muse_json_schema

_EXTRACT_SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "extract"
_CORE_MODULE_NAMES = (
    "__init__.py",
    "__main__.py",
    "config.py",
    "engine.py",
    "models.py",
    "prompts.py",
    "runner.py",
    "store.py",
)
_FORBIDDEN_DOMAIN_TERMS = (
    "sec_filing",
    "synthetic_invoice",
    "company_name",
    "vendor_name",
    "invoice_number",
    "10-K",
)


def test_core_modules_are_domain_free() -> None:
    for filename in _CORE_MODULE_NAMES:
        content = (_EXTRACT_SRC_DIR / filename).read_text(encoding="utf-8")
        for term in _FORBIDDEN_DOMAIN_TERMS:
            assert term not in content, f"Forbidden domain term {term!r} found in {filename}"


def test_builtin_doc_types_registered_and_muse_compatible() -> None:
    registered = list_doc_types()
    assert "sec_filing" in registered
    assert "synthetic_invoice" in registered

    sec_spec = get_doc_type("sec_filing")
    inv_spec = get_doc_type("synthetic_invoice")
    assert {f.field_path for f in sec_spec.fields} >= {
        "company_name",
        "cik",
        "filing_date",
        "total_revenue",
        "operating_income",
        "cash_equivalents",
    }
    assert {f.field_path for f in inv_spec.fields} == {
        "vendor_name",
        "invoice_number",
        "issue_date",
        "due_date",
        "subtotal_amount",
        "tax_amount",
        "total_amount",
        "currency",
    }

    muse_schema = prepare_muse_json_schema(ExtractionOutput)
    assert "properties" in muse_schema

    with pytest.raises(UnknownDocTypeError):
        get_doc_type("nonexistent_doc_type")


def test_extract_settings_derives_llm_adapter_settings(tmp_path: Path) -> None:
    settings = ExtractSettings(
        env="ci",
        database_url=SecretStr("postgres://u:secret@localhost:5432/db"),
        data_dir=tmp_path,
        openai_api_key=SecretStr("sk-test-openai"),
        anthropic_api_key=SecretStr("sk-ant-test"),
        gemini_api_key=SecretStr("AIza-test-key"),
    )
    llm_settings = settings.to_llm_adapter_settings()
    assert llm_settings.openai_api_key.get_secret_value() == "sk-test-openai"
    assert llm_settings.anthropic_api_key.get_secret_value() == "sk-ant-test"
    assert llm_settings.gemini_api_key.get_secret_value() == "AIza-test-key"
    assert llm_settings.database_url is not None
    assert llm_settings.database_url.get_secret_value() == "postgres://u:secret@localhost:5432/db"


def test_build_extraction_messages_formats_tokens_tables_and_truncation(tmp_path: Path) -> None:
    img_path = tmp_path / "p1.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\nfakepng")
    doc_id = hashlib.sha256(b"sample").hexdigest()
    tokens = [
        PageToken(token_id="p1_t0000", text="Total", bbox_norm=(0.1, 0.1, 0.2, 0.15)),
        PageToken(token_id="p1_t0001", text="42.50", bbox_norm=(0.22, 0.1, 0.35, 0.15)),
    ]
    parsed_doc = ParsedDocument(
        doc_id=doc_id,
        mime_type="application/pdf",
        page_count=2,
        pages=[
            ParsedPage(
                page_num=1,
                width_pt=612.0,
                height_pt=792.0,
                rotation_applied=0,
                ocr_used=False,
                text="Total 42.50",
                tokens=tokens,
                tables=[[["Metric", "Value"], ["Total", "42.50"]]],
                tokens_sha256=hashlib.sha256(b"t1").hexdigest(),
                image_path=str(img_path),
            ),
            ParsedPage(
                page_num=2,
                width_pt=612.0,
                height_pt=792.0,
                rotation_applied=0,
                ocr_used=True,
                ocr_confidence=88.5,
                text="Page two payload",
                tokens=[
                    PageToken(token_id="p2_t0000", text="Extra", bbox_norm=(0.1, 0.2, 0.2, 0.25))
                ],
                tables=[],
                tokens_sha256=hashlib.sha256(b"t2").hexdigest(),
                image_path=None,
            ),
        ],
    )
    spec = get_doc_type("synthetic_invoice")

    msgs_no_img = build_extraction_messages(parsed_doc, spec, locale_hint="en_GB")
    assert len(msgs_no_img) == 2
    assert msgs_no_img[0].role == "system"
    assert "vendor_name" in msgs_no_img[0].content
    assert "[p1_t0000]Total [p1_t0001]42.50" in msgs_no_img[1].content
    assert "Metric | Value" in msgs_no_img[1].content
    assert msgs_no_img[1].attachments == []

    msgs_with_img = build_extraction_messages(
        parsed_doc,
        spec,
        include_page_images=True,
    )
    assert len(msgs_with_img[1].attachments) == 1
    assert msgs_with_img[1].attachments[0].mime_type == "image/png"

    msgs_truncated = build_extraction_messages(
        parsed_doc,
        spec,
        max_page_chars=180,
    )
    assert "[TRUNCATED:" in msgs_truncated[1].content


def test_default_output_to_candidates_validates_schema_errors() -> None:
    spec = get_doc_type("synthetic_invoice")
    output = ExtractionOutput(
        fields=[
            ExtractedFieldOutput(
                field_path="vendor_name",
                value="Acme Corp",
                citation=CitationOutput(
                    page_num=1,
                    token_ids=["p1_t0000"],
                    source_quote="Acme Corp",
                ),
            ),
            ExtractedFieldOutput(
                field_path="vendor_name",
                value="Duplicate",
                citation=CitationOutput(
                    page_num=1,
                    token_ids=["p1_t0000"],
                    source_quote="Duplicate",
                ),
            ),
            ExtractedFieldOutput(
                field_path="hallucinated_field",
                value="123",
                citation=None,
            ),
        ]
    )
    candidates, rejected = default_output_to_candidates(output, spec)
    assert candidates == []

    rejected_by_path = [(r.field_path, r.reason_code) for r in rejected]
    assert rejected_by_path.count(("vendor_name", ReasonCode.SCHEMA_INVALID)) == 1
    assert ("hallucinated_field", ReasonCode.SCHEMA_INVALID) in rejected_by_path
    # Remaining 7 required fields were omitted
    assert ("total_amount", ReasonCode.SCHEMA_INVALID) in rejected_by_path
    assert len(rejected) == 9
    assert {c.field_path for c in candidates}.isdisjoint({r.field_path for r in rejected})


def test_custom_registered_doc_type_runs_without_core_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_name = "lab_certificate_test"
    spec = DocTypeSpec(
        name=custom_name,
        schema_version="1.0.0",
        description="Laboratory test certificate",
        system_prompt="Extract the sample identifier and measured mass.",
        fields=(
            FieldSpec(
                field_path="sample_id",
                value_type="string",
                description="Sample identifier",
                required=True,
            ),
            FieldSpec(
                field_path="measured_mass",
                value_type="number",
                description="Measured numeric mass",
                required=True,
            ),
        ),
    )
    register_doc_type(spec)
    try:
        html_path = tmp_path / "cert.html"
        html_bytes = (
            b"<html><body><p>Sample ID: LAB-9001</p><p>Measured Mass: 14.25</p></body></html>"
        )
        html_path.write_bytes(html_bytes)
        doc_id = hashlib.sha256(html_bytes).hexdigest()

        run_id = uuid4()

        def fake_call_structured(
            request: LLMRequest[ExtractionOutput], **kwargs: object
        ) -> LLMResponse[ExtractionOutput]:
            assert request.caller_service == "extract"
            assert request.run_id == run_id
            assert request.idempotency_key == f"{run_id}:{doc_id}:{spec.schema_version}"
            assert request.response_schema is spec.response_schema
            parsed = ExtractionOutput(
                fields=[
                    ExtractedFieldOutput(
                        field_path="sample_id",
                        value="LAB-9001",
                        citation=CitationOutput(
                            page_num=1,
                            token_ids=["p1_t0002"],
                            source_quote="LAB-9001",
                        ),
                    ),
                    ExtractedFieldOutput(
                        field_path="measured_mass",
                        value="14.25",
                        citation=CitationOutput(
                            page_num=1,
                            token_ids=["p1_t0005"],
                            source_quote="14.25",
                        ),
                    ),
                ]
            )
            return LLMResponse(
                parsed=parsed,
                raw_text=parsed.model_dump_json(),
                provider="openai",
                model="gpt-4o-mini",
                usage=TokenUsage(
                    input_tokens=100,
                    output_tokens=40,
                    total_tokens=140,
                    estimated_cost_usd=Decimal("0.000100"),
                    pricing_version="2026-12",
                ),
                latency_ms=12,
                attempts=1,
                prompt_sha256="a" * 64,
            )

        monkeypatch.setattr("extract.engine.call_structured", fake_call_structured)

        settings = ExtractSettings(
            env="ci",
            database_url=SecretStr("postgres://postgres:postgres@localhost:5432/unused"),
            data_dir=tmp_path / "data",
            openai_api_key=SecretStr("sk-test"),
        )
        outcome = extract_document(
            DocumentInput(
                doc_id=doc_id,
                doc_type=custom_name,
                mime_type="text/html",
                file_path=html_path,
            ),
            run_id=run_id,
            settings=settings,
        )
        assert outcome.status == "completed"
        assert len(outcome.verified_fields) == 2
        assert outcome.rejected_fields == []
        assert {vf.field_path: vf.value_raw for vf in outcome.verified_fields} == {
            "sample_id": "LAB-9001",
            "measured_mass": "14.25",
        }
    finally:
        DOC_TYPE_REGISTRY.pop(custom_name, None)


def test_sec_filing_prompt_unscaled_rule_and_dynamic_schema_name() -> None:
    from pydantic import BaseModel

    sec_spec = get_doc_type("sec_filing")
    assert "never pre-multiplied" in sec_spec.system_prompt
    assert "exact unscaled number as printed on the page" in sec_spec.system_prompt
    assert "or exact scaled numeric value" not in sec_spec.system_prompt

    class CustomEnvelope(BaseModel):
        value: str

    custom_spec = DocTypeSpec(
        name="custom_schema_prompt_test",
        schema_version="1.0.0",
        description="Custom schema name prompt test",
        fields=(FieldSpec(field_path="item", value_type="string", description="desc"),),
        system_prompt="Extract item.",
        response_schema=CustomEnvelope,
    )
    tokens = [PageToken(token_id="p1_t0000", text="Alpha", bbox_norm=(0.1, 0.1, 0.2, 0.2))]
    parsed_doc = ParsedDocument(
        doc_id="a" * 64,
        mime_type="application/pdf",
        page_count=1,
        pages=[
            ParsedPage(
                page_num=1,
                width_pt=612.0,
                height_pt=792.0,
                rotation_applied=0,
                ocr_used=False,
                text="Alpha",
                tokens=tokens,
                tables=[],
                tokens_sha256="b" * 64,
            )
        ],
    )
    messages = build_extraction_messages(parsed_doc, custom_spec)
    assert "CustomEnvelope" in messages[0].content
    assert "ExtractionOutput" not in messages[0].content


def test_build_extraction_messages_bounds_page_image_bytes_and_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(prompts_mod, "MAX_PAGE_IMAGE_BYTES", 50)
    monkeypatch.setattr(prompts_mod, "MAX_PAGE_IMAGE_COUNT", 2)

    small_p1 = tmp_path / "p1.png"
    small_p1.write_bytes(b"\x89PNG" + b"a" * 20)  # 24 bytes
    oversized_p2 = tmp_path / "p2.png"
    oversized_p2.write_bytes(b"\x89PNG" + b"b" * 60)  # 64 bytes > remaining 26 bytes
    empty_p3 = tmp_path / "p3.png"
    empty_p3.write_bytes(b"")  # 0 bytes skipped
    small_p4 = tmp_path / "p4.png"
    small_p4.write_bytes(b"\x89PNG" + b"c" * 16)  # 20 bytes <= remaining 26 bytes
    small_p5 = tmp_path / "p5.png"
    small_p5.write_bytes(b"\x89PNG" + b"d" * 1)  # 5 bytes, but count limit (2) already reached

    pages = []
    for idx, img in enumerate((small_p1, oversized_p2, empty_p3, small_p4, small_p5), start=1):
        tok = PageToken(token_id=f"p{idx}_t0000", text="Word", bbox_norm=(0.1, 0.1, 0.2, 0.2))
        pages.append(
            ParsedPage(
                page_num=idx,
                width_pt=612.0,
                height_pt=792.0,
                rotation_applied=0,
                ocr_used=False,
                text="Word",
                tokens=[tok],
                tables=[],
                tokens_sha256="c" * 64,
                image_path=str(img),
            )
        )

    parsed_doc = ParsedDocument(
        doc_id="d" * 64,
        mime_type="application/pdf",
        page_count=len(pages),
        pages=pages,
    )
    spec = get_doc_type("synthetic_invoice")
    messages = build_extraction_messages(parsed_doc, spec, include_page_images=True)
    # Only p1 (24B) and p4 (20B) fit within MAX_PAGE_IMAGE_BYTES=50 and MAX_PAGE_IMAGE_COUNT=2
    assert len(messages[1].attachments) == 2


def test_long_document_evidence_and_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = DocTypeSpec(
        name="long_test",
        schema_version="1",
        description="test",
        system_prompt="Extract the most recent period.",
        fields=(FieldSpec(field_path="target", value_type="string", description="Target"),),
    )
    register_doc_type(spec)
    html = (
        "<html><body>period 2024 " + " filler" * 400 + " period 2025 NEEDLE</body></html>"
    ).encode()
    path = tmp_path / "document.html"
    path.write_bytes(html)
    doc_id = hashlib.sha256(html).hexdigest()
    settings = ExtractSettings(
        env="ci",
        database_url=SecretStr("postgres://unused"),
        data_dir=tmp_path / "data",
        extract_max_page_chars=500,
    )
    requests: list[LLMRequest[ExtractionOutput]] = []
    conflicting = False
    invalid_late = False
    selection_choice: int | None = None

    def fake_call(
        request: LLMRequest[ExtractionOutput], **kwargs: object
    ) -> LLMResponse[ExtractionOutput]:
        import re

        requests.append(request)
        content = request.messages[1].content
        if request.response_schema.__name__ == "_CandidateSelection":
            assert "surrounding text" in content
            assert "Candidate 3:" in content
            assert "2024" in content and "2025" in content
            assert "most recent period" in request.messages[0].content
            selected = request.response_schema.model_validate({"candidate_index": selection_choice})
            return LLMResponse(
                parsed=selected,
                raw_text=selected.model_dump_json(),
                provider="openai",
                model="test",
                usage=TokenUsage(
                    input_tokens=1,
                    output_tokens=1,
                    total_tokens=2,
                    estimated_cost_usd=Decimal("0"),
                    pricing_version="test",
                ),
                latency_ms=1,
                attempts=1,
                prompt_sha256="a" * 64,
            )
        match = re.search(r"\[(p1_t\d+)\]NEEDLE", content)
        value = "WRONG" if match is not None and invalid_late else "NEEDLE"
        quote = "NEEDLE"
        if match is None and conflicting:
            match = re.search(r"\[(p1_t(?:0002|0200))\]filler", content)
            quote = "filler"
            value = "filler"
        fields = (
            []
            if match is None
            else [
                ExtractedFieldOutput(
                    field_path="target",
                    value=value,
                    citation=CitationOutput(
                        page_num=1,
                        token_ids=[match.group(1)],
                        source_quote=quote,
                    ),
                )
            ]
        )
        parsed = ExtractionOutput(fields=fields)
        return LLMResponse(
            parsed=parsed,
            raw_text=parsed.model_dump_json(),
            provider="openai",
            model="test",
            usage=TokenUsage(
                input_tokens=1,
                output_tokens=1,
                total_tokens=2,
                estimated_cost_usd=Decimal("0"),
                pricing_version="test",
            ),
            latency_ms=1,
            attempts=1,
            prompt_sha256="a" * 64,
        )

    monkeypatch.setattr("extract.engine.call_structured", fake_call)
    try:
        doc = DocumentInput(
            doc_id=doc_id, doc_type=spec.name, mime_type="text/html", file_path=path
        )
        outcome = extract_document(doc, run_id=uuid4(), settings=settings)
        assert len(requests) > 1
        assert all(len(request.messages[1].content) <= 500 for request in requests)
        assert len({request.idempotency_key for request in requests}) == len(requests)
        assert outcome.status == "completed"
        assert outcome.verified_fields[0].value_raw == "NEEDLE"
        assert outcome.token_input == len(requests)
        conflicting = True
        conflict = extract_document(doc, run_id=uuid4(), settings=settings)
        assert conflict.status == "partial"
        assert not conflict.verified_fields
        assert conflict.rejected_fields[0].reason_code == ReasonCode.SCHEMA_INVALID
        selection_choice = 3
        selected = extract_document(doc, run_id=uuid4(), settings=settings)
        assert selected.status == "completed"
        assert selected.verified_fields[0].value_raw == "NEEDLE"
        invalid_late = True
        failed = extract_document(doc, run_id=uuid4(), settings=settings)
        assert failed.status == "partial"
        assert not failed.verified_fields
        assert any(r.reason_code == ReasonCode.VALUE_MISMATCH for r in failed.rejected_fields)
        path.write_text("changed", encoding="utf-8")
        with pytest.raises(ValueError, match="does not match doc_id"):
            extract_document(doc, run_id=uuid4(), settings=settings)
        assert len(requests) > 1
    finally:
        DOC_TYPE_REGISTRY.pop(spec.name, None)


def test_verify_rejects_mismatched_document_before_parsing(tmp_path: Path) -> None:
    from extract.runner import verify_candidates_file

    source = tmp_path / "document.html"
    source.write_text("<html>changed</html>", encoding="utf-8")
    candidates = tmp_path / "candidates.json"
    candidates.write_text("[]", encoding="utf-8")
    settings = ExtractSettings(
        env="ci", database_url=SecretStr("postgres://unused"), data_dir=tmp_path / "data"
    )
    with pytest.raises(ValueError, match="does not match doc_id"):
        verify_candidates_file(
            file_path=source, doc_id="a" * 64, candidates_path=candidates, settings=settings
        )
    assert not settings.pages_cache_dir().exists()


def test_doc_type_discovery_finds_added_package_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import extract.doc_types as package

    module = tmp_path / "new_document.py"
    module.write_text(
        "from extract.doc_types.base import DocTypeSpec, FieldSpec\n"
        'NEW_DOCUMENT_DOC_TYPE = DocTypeSpec(name="new_document", schema_version="1", '
        'description="test", system_prompt="Extract.", '
        'fields=(FieldSpec(field_path="id", value_type="string", description="id"),))\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(package, "__file__", str(tmp_path / "__init__.py"))
    monkeypatch.setattr(package, "__path__", [str(tmp_path)])
    try:
        package._discover_doc_types()
        assert get_doc_type("new_document").fields[0].field_path == "id"
    finally:
        DOC_TYPE_REGISTRY.pop("new_document", None)
        package.__dict__.pop("NEW_DOCUMENT_DOC_TYPE", None)


def test_scaled_evidence_is_present_in_later_batches(tmp_path: Path) -> None:
    from core_verify import parse_document
    from extract.prompts import build_extraction_batches

    html = ("<html><body>in millions " + " filler" * 400 + " 42</body></html>").encode()
    path = tmp_path / "scale.html"
    path.write_bytes(html)
    doc = parse_document(path, hashlib.sha256(html).hexdigest(), cache_dir=tmp_path / "cache")
    spec = get_doc_type("sec_filing")
    batches = build_extraction_batches(doc, spec, max_page_chars=500)
    late = next(messages[1].content for messages in batches if "]42" in messages[1].content)
    assert "]millions" in late
    assert all(len(messages[1].content) <= 500 for messages in batches)
    for first, second in itertools.pairwise(batches):
        import re

        a = set(re.findall(r"\[p1_t\d+\]filler", first[1].content))
        b = set(re.findall(r"\[p1_t\d+\]filler", second[1].content))
        assert a & b


def test_snapshot_enforces_type_and_copy_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from core_verify import DocumentParseError
    from extract.engine import parse_verified_document

    fifo = tmp_path / "pipe.html"
    os.mkfifo(fifo)
    with pytest.raises(DocumentParseError, match="regular file"):
        parse_verified_document(
            fifo, "a" * 64, render_png_dir=tmp_path / "images", cache_dir=tmp_path / "cache"
        )
    source = tmp_path / "large.html"
    source.write_bytes(b"<html>" + b"x" * 200)
    monkeypatch.setattr("extract.engine.MAX_HTML_BYTES", 100)
    with pytest.raises(DocumentParseError, match="byte limit"):
        parse_verified_document(
            source, "a" * 64, render_png_dir=tmp_path / "images", cache_dir=tmp_path / "cache"
        )
    original_fstat = os.fstat

    def stale_fstat(fd: int) -> os.stat_result:
        real = original_fstat(fd)
        values = list(real)
        values[6] = 10
        return os.stat_result(values)

    monkeypatch.setattr("extract.engine.os.fstat", stale_fstat)
    with pytest.raises(DocumentParseError, match="byte limit"):
        parse_verified_document(
            source, "a" * 64, render_png_dir=tmp_path / "images", cache_dir=tmp_path / "cache"
        )


def test_scaled_late_value_requires_scale_citation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import re

    spec = DocTypeSpec(
        name="scale_test",
        schema_version="1",
        description="test",
        system_prompt="Extract.",
        fields=(
            FieldSpec(
                field_path="amount", value_type="number", description="amount", supports_scale=True
            ),
        ),
    )
    register_doc_type(spec)
    html = ("<html><body>in millions " + " filler" * 400 + " 42</body></html>").encode()
    path = tmp_path / "document.html"
    path.write_bytes(html)
    doc = DocumentInput(
        doc_id=hashlib.sha256(html).hexdigest(),
        doc_type=spec.name,
        mime_type="text/html",
        file_path=path,
    )
    settings = ExtractSettings(
        env="ci",
        database_url=SecretStr("postgres://unused"),
        data_dir=tmp_path / "data",
        extract_max_page_chars=500,
    )
    use_scale = False

    def fake_call(
        request: LLMRequest[ExtractionOutput], **kwargs: object
    ) -> LLMResponse[ExtractionOutput]:
        content = request.messages[1].content
        amount = re.search(r"\[(p1_t\d+)\]42", content)
        scale = re.search(r"\[(p1_t\d+)\]millions", content)
        fields = []
        if amount is not None:
            assert scale is not None
            fields.append(
                ExtractedFieldOutput(
                    field_path="amount",
                    value="42",
                    scale_factor=1000000 if use_scale else 1,
                    citation=CitationOutput(
                        page_num=1, token_ids=[amount.group(1)], source_quote="42"
                    ),
                    scale_citation=(
                        CitationOutput(
                            page_num=1, token_ids=[scale.group(1)], source_quote="millions"
                        )
                        if use_scale
                        else None
                    ),
                )
            )
        parsed = ExtractionOutput(fields=fields)
        return LLMResponse(
            parsed=parsed,
            raw_text=parsed.model_dump_json(),
            provider="openai",
            model="test",
            usage=TokenUsage(
                input_tokens=1,
                output_tokens=1,
                total_tokens=2,
                estimated_cost_usd=Decimal("0"),
                pricing_version="test",
            ),
            latency_ms=1,
            attempts=1,
            prompt_sha256="a" * 64,
        )

    monkeypatch.setattr("extract.engine.call_structured", fake_call)
    try:
        missing = extract_document(doc, run_id=uuid4(), settings=settings)
        assert not missing.verified_fields
        assert any(r.reason_code == ReasonCode.SCALE_UNVERIFIED for r in missing.rejected_fields)
        use_scale = True
        verified = extract_document(doc, run_id=uuid4(), settings=settings)
        assert verified.status == "completed"
        assert verified.verified_fields[0].scale_factor == 1000000
    finally:
        DOC_TYPE_REGISTRY.pop(spec.name, None)


def test_scale_declarations_are_scoped_and_follow_continuations() -> None:
    from extract.prompts import applicable_scale_context

    def page(number: int, words: str) -> ParsedPage:
        tokens = [
            PageToken(token_id=f"p{number}_t{i:04}", text=word, bbox_norm=(0.1, 0.1, 0.2, 0.2))
            for i, word in enumerate(words.split())
        ]
        return ParsedPage(
            page_num=number,
            width_pt=100,
            height_pt=100,
            rotation_applied=0,
            ocr_used=False,
            text=words,
            tokens=tokens,
            tables=[],
            tokens_sha256="a" * 64,
        )

    pages = [
        page(1, "Amounts in millions"),
        page(2, "Table continued 42"),
        page(3, "The population grew by one million people 42"),
        page(4, "Revenue in millions of customers 42"),
    ]
    doc = ParsedDocument(doc_id="a" * 64, mime_type="text/html", page_count=4, pages=pages)
    assert "p1_t0002" in applicable_scale_context(doc, 2)
    assert not applicable_scale_context(doc, 3)
    assert not applicable_scale_context(doc, 4)


def test_batch_budgets_fail_before_provider_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core_verify import parse_document
    from extract.prompts import build_extraction_batches

    html = ("<html><body>" + " filler" * 400 + "</body></html>").encode()
    path = tmp_path / "document.html"
    path.write_bytes(html)
    doc_id = hashlib.sha256(html).hexdigest()
    parsed = parse_document(path, doc_id, cache_dir=tmp_path / "cache")
    monkeypatch.setattr("extract.prompts.MAX_BATCH_REQUESTS", 1)
    with pytest.raises(ValueError, match="request budget"):
        build_extraction_batches(parsed, get_doc_type("sec_filing"), max_page_chars=500)

    image_path = tmp_path / "page.png"
    image_path.write_bytes(b"not a real png")
    image_doc = parsed.model_copy(
        update={"pages": [parsed.pages[0].model_copy(update={"image_path": str(image_path)})]}
    )
    monkeypatch.setattr("extract.prompts.MAX_BATCH_REQUESTS", 128)
    monkeypatch.setattr("extract.prompts.MAX_PAGE_IMAGE_COUNT", 1)
    with pytest.raises(ValueError, match="image budget"):
        build_extraction_batches(
            image_doc, get_doc_type("sec_filing"), max_page_chars=500, include_page_images=True
        )


def test_continued_page_accepts_verified_previous_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def page(number: int, words: str) -> ParsedPage:
        tokens = [
            PageToken(token_id=f"p{number}_t{i:04}", text=word, bbox_norm=(0.1, 0.1, 0.2, 0.2))
            for i, word in enumerate(words.split())
        ]
        return ParsedPage(
            page_num=number,
            width_pt=100,
            height_pt=100,
            rotation_applied=0,
            ocr_used=False,
            text=words,
            tokens=tokens,
            tables=[],
            tokens_sha256="a" * 64,
        )

    pages = [page(1, "Amounts in millions"), page(2, "Table continued 42")]
    parsed = ParsedDocument(doc_id="a" * 64, mime_type="text/html", page_count=2, pages=pages)
    spec = DocTypeSpec(
        name="continued_test",
        schema_version="1",
        description="test",
        system_prompt="Extract.",
        fields=(
            FieldSpec(
                field_path="amount", value_type="number", description="amount", supports_scale=True
            ),
        ),
    )
    register_doc_type(spec)
    monkeypatch.setattr("extract.engine.parse_verified_document", lambda *a, **k: parsed)
    payload = ExtractionOutput(
        fields=[
            ExtractedFieldOutput(
                field_path="amount",
                value="42",
                scale_factor=1000000,
                citation=CitationOutput(page_num=2, token_ids=["p2_t0002"], source_quote="42"),
                scale_citation=CitationOutput(
                    page_num=1, token_ids=["p1_t0002"], source_quote="millions"
                ),
            )
        ]
    )

    def fake_call(
        request: LLMRequest[ExtractionOutput], **kwargs: object
    ) -> LLMResponse[ExtractionOutput]:
        return LLMResponse(
            parsed=payload,
            raw_text=payload.model_dump_json(),
            provider="openai",
            model="test",
            usage=TokenUsage(
                input_tokens=1,
                output_tokens=1,
                total_tokens=2,
                estimated_cost_usd=Decimal("0"),
                pricing_version="test",
            ),
            latency_ms=1,
            attempts=1,
            prompt_sha256="a" * 64,
        )

    monkeypatch.setattr("extract.engine.call_structured", fake_call)
    try:
        doc = DocumentInput(
            doc_id="a" * 64,
            doc_type=spec.name,
            mime_type="text/html",
            file_path=tmp_path / "unused.html",
        )
        outcome = extract_document(
            doc,
            run_id=uuid4(),
            settings=ExtractSettings(
                env="ci", database_url=SecretStr("postgres://unused"), data_dir=tmp_path / "data"
            ),
        )
        assert outcome.status == "completed"
        assert outcome.verified_fields[0].scale_factor == 1000000
    finally:
        DOC_TYPE_REGISTRY.pop(spec.name, None)


def test_currency_qualified_scale_is_local_to_table() -> None:
    from core_verify.scale import page_scale_context, scale_context_for_citation

    words = ["Amounts", "in", "$", "millions", "Revenue", "42", "Count", "Total", "7"]
    tokens = [
        PageToken(token_id=f"p1_t{i:04}", text=word, bbox_norm=(0.1, 0.1, 0.2, 0.2))
        for i, word in enumerate(words)
    ]
    page = ParsedPage(
        page_num=1,
        width_pt=100,
        height_pt=100,
        rotation_applied=0,
        ocr_used=False,
        text=" ".join(words),
        tokens=tokens,
        tables=[[["Revenue", "42"]], [["Count", "Total", "7"]]],
        tokens_sha256="a" * 64,
    )
    doc = ParsedDocument(doc_id="a" * 64, mime_type="application/pdf", page_count=1, pages=[page])
    assert "[p1_t0003]millions" in page_scale_context(page)
    first, first_ambiguous = scale_context_for_citation(doc, 1, ["p1_t0005"])
    second, second_ambiguous = scale_context_for_citation(doc, 1, ["p1_t0008"])
    assert "[p1_t0003]millions" in first and not first_ambiguous
    assert second == "" and not second_ambiguous

    ambiguous_page = page.model_copy(update={"tables": [[["missing"]], [["Count", "7"]]]})
    ambiguous_doc = doc.model_copy(update={"pages": [ambiguous_page]})
    _, ambiguous = scale_context_for_citation(ambiguous_doc, 1, ["p1_t0008"])
    assert ambiguous


def test_adjacent_undeclared_table_is_never_read_as_unscaled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    words = ["Amounts", "in", "$", "millions", "Revenue", "42", "Count", "Total", "7"]
    tokens = [
        PageToken(token_id=f"p1_t{i:04}", text=word, bbox_norm=(0.1, 0.1, 0.2, 0.2))
        for i, word in enumerate(words)
    ]
    page = ParsedPage(
        page_num=1,
        width_pt=100,
        height_pt=100,
        rotation_applied=0,
        ocr_used=False,
        text=" ".join(words),
        tokens=tokens,
        tables=[[["Revenue", "42"]], [["Count", "Total", "7"]]],
        tokens_sha256="a" * 64,
    )
    parsed = ParsedDocument(
        doc_id="a" * 64, mime_type="application/pdf", page_count=1, pages=[page]
    )
    spec = DocTypeSpec(
        name="table_scope_test",
        schema_version="1",
        description="test",
        system_prompt="Extract.",
        fields=(
            FieldSpec(
                field_path="value", value_type="number", description="value", supports_scale=True
            ),
        ),
    )
    register_doc_type(spec)
    monkeypatch.setattr("extract.engine.parse_verified_document", lambda *args, **kwargs: parsed)
    use_wrong_scale = False

    def fake_call(
        request: LLMRequest[ExtractionOutput], **kwargs: object
    ) -> LLMResponse[ExtractionOutput]:
        payload = ExtractionOutput(
            fields=[
                ExtractedFieldOutput(
                    field_path="value",
                    value="7",
                    scale_factor=1000000 if use_wrong_scale else 1,
                    citation=CitationOutput(page_num=1, token_ids=["p1_t0008"], source_quote="7"),
                    scale_citation=CitationOutput(
                        page_num=1, token_ids=["p1_t0003"], source_quote="millions"
                    )
                    if use_wrong_scale
                    else None,
                )
            ]
        )
        return LLMResponse(
            parsed=payload,
            raw_text=payload.model_dump_json(),
            provider="openai",
            model="test",
            usage=TokenUsage(
                input_tokens=1,
                output_tokens=1,
                total_tokens=2,
                estimated_cost_usd=Decimal("0"),
                pricing_version="test",
            ),
            latency_ms=1,
            attempts=1,
            prompt_sha256="a" * 64,
        )

    monkeypatch.setattr("extract.engine.call_structured", fake_call)
    doc = DocumentInput(
        doc_id="a" * 64,
        doc_type=spec.name,
        mime_type="application/pdf",
        file_path=tmp_path / "unused.pdf",
    )
    settings = ExtractSettings(
        env="ci", database_url=SecretStr("postgres://unused"), data_dir=tmp_path
    )
    try:
        result = extract_document(doc, run_id=uuid4(), settings=settings)
        assert not result.verified_fields
        assert any(r.reason_code == ReasonCode.SCALE_UNVERIFIED for r in result.rejected_fields)
        use_wrong_scale = True
        result = extract_document(doc, run_id=uuid4(), settings=settings)
        assert not result.verified_fields
        assert any(r.reason_code == ReasonCode.SCALE_UNVERIFIED for r in result.rejected_fields)
    finally:
        DOC_TYPE_REGISTRY.pop(spec.name, None)


def test_continuation_requires_matching_table_evidence() -> None:
    from core_verify.scale import scale_context_for_citation

    def make_page(number: int, words: str, table: list[list[str]]) -> ParsedPage:
        tokens = [
            PageToken(token_id=f"p{number}_t{i:04}", text=word, bbox_norm=(0.1, 0.1, 0.2, 0.2))
            for i, word in enumerate(words.split())
        ]
        return ParsedPage(
            page_num=number,
            width_pt=100,
            height_pt=100,
            rotation_applied=0,
            ocr_used=False,
            text=words,
            tokens=tokens,
            tables=[table],
            tokens_sha256="a" * 64,
        )

    first = make_page(1, "Amounts in USD millions Revenue 42", [["Revenue", "42"]])
    second = make_page(2, "Table continued Revenue 55", [["Revenue", "55"]])
    doc = ParsedDocument(
        doc_id="a" * 64, mime_type="application/pdf", page_count=2, pages=[first, second]
    )
    context, ambiguous = scale_context_for_citation(doc, 2, ["p2_t0003"])
    assert "[p1_t0003]millions" in context and not ambiguous
    other = make_page(2, "Table continued Employees 55", [["Employees", "55"]])
    _, ambiguous = scale_context_for_citation(
        doc.model_copy(update={"pages": [first, other]}), 2, ["p2_t0003"]
    )
    assert ambiguous


def test_distant_scale_declaration_requires_review() -> None:
    from core_verify.scale import scale_context_for_citation

    words = ["Amounts", "in", "millions", *(["unrelated"] * 40), "Revenue", "42"]
    tokens = [
        PageToken(token_id=f"p1_t{i:04}", text=word, bbox_norm=(0.1, 0.1, 0.2, 0.2))
        for i, word in enumerate(words)
    ]
    page = ParsedPage(
        page_num=1,
        width_pt=100,
        height_pt=100,
        rotation_applied=0,
        ocr_used=False,
        text=" ".join(words),
        tokens=tokens,
        tables=[[["Revenue", "42"]]],
        tokens_sha256="a" * 64,
    )
    doc = ParsedDocument(doc_id="a" * 64, mime_type="application/pdf", page_count=1, pages=[page])
    context, ambiguous = scale_context_for_citation(doc, 1, [tokens[-1].token_id])
    assert not context and ambiguous
