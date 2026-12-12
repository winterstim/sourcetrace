import hashlib
from collections import Counter
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, SecretStr, ValidationError

from core_verify import (
    DocumentParseError,
    FieldCandidate,
    PageToken,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    RejectedField,
    compute_tokens_sha256,
    verify_extraction,
)
from extract.config import ExtractSettings
from extract.doc_types import (
    SEC_FILING_DOC_TYPE,
    SYNTHETIC_INVOICE_DOC_TYPE,
    DocTypeSpec,
    FieldSpec,
    default_output_to_candidates,
)
from extract.errors import DocumentPathError
from extract.models import (
    CitationOutput,
    DocumentInput,
    ExtractedFieldOutput,
    ExtractionOutput,
    ManifestEntry,
    reason_priority,
)
from extract.prompts import build_extraction_messages
from extract.store import load_manifest_documents, resolve_document_path
from llm_adapter.drivers import prepare_compat_json_schema

_SAFE_SEGMENT_ST = st.text(
    alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd"), whitelist_characters="_-"),
    min_size=1,
    max_size=10,
)
_WORD_ST = st.text(
    alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd")),
    min_size=1,
    max_size=12,
)
_DOC_ID_A = "a" * 64


def _make_settings(tmp_path: Path) -> ExtractSettings:
    return ExtractSettings(
        env="ci",
        database_url=SecretStr("postgres://postgres:postgres@localhost:5432/unused"),
        data_dir=tmp_path / "data",
        llm_api_key=SecretStr("sk-test-placeholder"),
    )


def _build_parsed_doc(pages_words: list[list[str]]) -> ParsedDocument:
    pages: list[ParsedPage] = []
    for page_idx, words in enumerate(pages_words, start=1):
        tokens: list[PageToken] = []
        for tok_idx, word in enumerate(words):
            y0 = round(0.05 + (tok_idx % 15) * 0.05, 4)
            tokens.append(
                PageToken(
                    token_id=f"p{page_idx}_t{tok_idx:04d}",
                    text=word,
                    bbox_norm=(0.1, y0, 0.3, round(y0 + 0.03, 4)),
                )
            )
        pages.append(
            ParsedPage(
                page_num=page_idx,
                width_pt=612.0,
                height_pt=792.0,
                rotation_applied=0,
                ocr_used=False,
                ocr_confidence=None,
                text=" ".join(words),
                tokens=tokens,
                tables=[],
                tokens_sha256=compute_tokens_sha256(tokens),
                image_path=None,
            )
        )
    return ParsedDocument(
        doc_id=_DOC_ID_A,
        mime_type="application/pdf",
        page_count=len(pages),
        pages=pages,
    )


@given(code=st.sampled_from(list(ReasonCode)))
@settings(max_examples=40)
def test_property_reason_priority_bounds_and_determinism(code: ReasonCode) -> None:
    prio = reason_priority(code)
    assert type(prio) is int
    assert 1 <= prio <= 5
    assert prio == reason_priority(code)


def test_reason_priority_severity_ordering() -> None:
    assert reason_priority(ReasonCode.LLM_ERROR) == 1
    assert reason_priority(ReasonCode.SCHEMA_INVALID) == 1
    assert reason_priority(ReasonCode.VALUE_MISMATCH) == 2
    assert reason_priority(ReasonCode.SCALE_UNVERIFIED) == 2
    assert reason_priority(ReasonCode.TOKEN_MISMATCH) == 3
    assert reason_priority(ReasonCode.NO_CITATION) == 3
    assert reason_priority(ReasonCode.DATE_AMBIGUOUS) == 3
    assert reason_priority(ReasonCode.OCR_LOW_CONFIDENCE) == 3
    assert reason_priority(ReasonCode.LLM_REFUSED) == 4


@given(
    pages_words=st.lists(
        st.lists(_WORD_ST, min_size=1, max_size=12),
        min_size=1,
        max_size=4,
    ),
    max_page_chars=st.integers(min_value=1, max_value=4000),
)
@settings(max_examples=60)
def test_property_build_extraction_messages_bounds_prompt_chars(
    pages_words: list[list[str]],
    max_page_chars: int,
) -> None:
    parsed_doc = _build_parsed_doc(pages_words)
    messages = build_extraction_messages(
        parsed_doc,
        SYNTHETIC_INVOICE_DOC_TYPE,
        locale_hint="en_US",
        max_page_chars=max_page_chars,
    )
    assert len(messages) == 2
    assert messages[0].role == "system"
    assert messages[1].role == "user"

    user_content = messages[1].content
    header = (
        f"Document metadata:\n"
        f"- doc_id: {parsed_doc.doc_id}\n"
        f"- doc_type: {SYNTHETIC_INVOICE_DOC_TYPE.name}\n"
        f"- page_count: {parsed_doc.page_count}\n"
        f"- locale_hint: en_US\n"
    )
    assert user_content.startswith(header)

    omitted_marker = "\n[TRUNCATED: remaining pages omitted due to prompt character budget]\n"
    overflow_marker = "\n[TRUNCATED: page content exceeded prompt character budget]\n"

    if "[TRUNCATED:" not in user_content:
        assert len(user_content) <= max_page_chars
        for page in parsed_doc.pages:
            for tok in page.tokens:
                assert f"[{tok.token_id}]{tok.text}" in user_content
    else:
        max_possible = max(max_page_chars, len(header)) + max(
            len(omitted_marker),
            len(overflow_marker),
        )
        assert len(user_content) <= max_possible
        if max_page_chars <= len(header):
            assert user_content == header + omitted_marker


def test_build_extraction_messages_bounds_tables_and_skips_missing_images(
    tmp_path: Path,
) -> None:
    large_table = [[f"r{r}c{c}" for c in range(16)] for r in range(50)]
    tokens = [PageToken(token_id="p1_t0000", text="Header", bbox_norm=(0.1, 0.1, 0.2, 0.15))]
    parsed_doc = ParsedDocument(
        doc_id=_DOC_ID_A,
        mime_type="application/pdf",
        page_count=1,
        pages=[
            ParsedPage(
                page_num=1,
                width_pt=612.0,
                height_pt=792.0,
                rotation_applied=0,
                ocr_used=False,
                ocr_confidence=None,
                text="Header",
                tokens=tokens,
                tables=[large_table],
                tokens_sha256=compute_tokens_sha256(tokens),
                image_path=str(tmp_path / "does_not_exist.png"),
            )
        ],
    )
    messages = build_extraction_messages(
        parsed_doc,
        SEC_FILING_DOC_TYPE,
        include_page_images=True,
    )
    user_text = messages[1].content
    assert "r0c0" in user_text
    assert "r39c11" in user_text
    assert "r40c0" not in user_text
    assert "r0c12" not in user_text
    assert messages[1].attachments == []


@given(
    spec_choice=st.sampled_from([SEC_FILING_DOC_TYPE, SYNTHETIC_INVOICE_DOC_TYPE]),
    selected_indices=st.lists(st.integers(min_value=0, max_value=5), min_size=0, max_size=8),
    include_unknown=st.booleans(),
    use_refused=st.booleans(),
)
@settings(max_examples=60)
def test_property_default_output_to_candidates_conservation(
    spec_choice: DocTypeSpec,
    selected_indices: list[int],
    include_unknown: bool,
    use_refused: bool,
) -> None:
    field_specs = spec_choice.fields
    fields_payload: list[ExtractedFieldOutput] = []
    for raw_idx in selected_indices:
        spec_field = field_specs[raw_idx % len(field_specs)]
        if use_refused:
            fields_payload.append(
                ExtractedFieldOutput(
                    field_path=spec_field.field_path,
                    value=None,
                    status="refused",
                    refusal_reason="Not visible",
                    citation=None,
                )
            )
        else:
            fields_payload.append(
                ExtractedFieldOutput(
                    field_path=spec_field.field_path,
                    value="sample",
                    citation=CitationOutput(
                        page_num=1,
                        token_ids=["p1_t0000"],
                        source_quote="sample",
                    ),
                )
            )

    if include_unknown:
        fields_payload.append(
            ExtractedFieldOutput(field_path="unknown_extra_field", value="x", citation=None)
        )

    output = ExtractionOutput(fields=fields_payload)
    candidates, schema_rejected = default_output_to_candidates(output, spec_choice)

    expected_by_path = {fs.field_path: fs for fs in field_specs}
    path_counts = Counter(item.field_path for item in fields_payload)
    expected_unique_known = {
        path for path, count in path_counts.items() if count == 1 and path in expected_by_path
    }
    expected_rejected_paths = {
        path for path, count in path_counts.items() if count > 1 or path not in expected_by_path
    } | {fs.field_path for fs in field_specs if fs.required and fs.field_path not in path_counts}

    cand_paths = [c.field_path for c in candidates]
    rej_paths = [r.field_path for r in schema_rejected]
    assert len(cand_paths) == len(set(cand_paths))
    assert len(rej_paths) == len(set(rej_paths))
    assert set(cand_paths) == expected_unique_known
    assert set(rej_paths) == expected_rejected_paths
    assert set(cand_paths).isdisjoint(set(rej_paths))

    for cand in candidates:
        assert cand.value_type == expected_by_path[cand.field_path].value_type
    for rej in schema_rejected:
        assert rej.reason_code == ReasonCode.SCHEMA_INVALID


def test_default_output_to_candidates_type_error_and_custom_hook() -> None:
    class OtherModel(BaseModel):
        item: str

    with pytest.raises(TypeError, match="Expected ExtractionOutput"):
        default_output_to_candidates(OtherModel(item="x"), SEC_FILING_DOC_TYPE)

    def custom_converter(
        parsed: BaseModel,
        spec: DocTypeSpec,
    ) -> tuple[list[FieldCandidate], list[RejectedField]]:
        assert isinstance(parsed, OtherModel)
        return (
            [
                FieldCandidate(
                    field_path=spec.fields[0].field_path,
                    value=parsed.item,
                    value_type=spec.fields[0].value_type,
                )
            ],
            [],
        )

    custom_spec = DocTypeSpec(
        name="custom_hook_test",
        schema_version="1.0.0",
        description="Custom converter test",
        fields=(FieldSpec(field_path="custom_field", value_type="string", description="desc"),),
        system_prompt="Prompt",
        response_schema=OtherModel,
        to_candidates=custom_converter,
    )
    cands, rejected = default_output_to_candidates(OtherModel(item="ok"), custom_spec)
    assert len(cands) == 1
    assert cands[0].value == "ok"
    assert rejected == []


@given(
    prefix=st.lists(_SAFE_SEGMENT_ST, min_size=1, max_size=3),
    bad_seg=st.sampled_from(["..", ".", "", "sub\\file"]),
    suffix=st.lists(_SAFE_SEGMENT_ST, min_size=1, max_size=2),
)
@settings(max_examples=60)
def test_property_resolve_document_path_rejects_unsafe_relative_segments(
    prefix: list[str],
    bad_seg: str,
    suffix: list[str],
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    settings_obj = _make_settings(tmp_path_factory.mktemp("prop_path"))
    unsafe_rel = "/".join([*prefix, bad_seg, *suffix])
    with pytest.raises(ValueError):
        resolve_document_path(unsafe_rel, settings_obj)


def test_resolve_document_path_precedence_and_missing_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings_obj = _make_settings(tmp_path)
    ingest_file = settings_obj.ingest_root() / "docs" / "sample.pdf"
    data_file = settings_obj.data_dir / "docs" / "sample.pdf"
    manifest_dir = tmp_path / "manifest_dir"
    manifest_file = manifest_dir / "docs" / "sample.pdf"
    cwd_dir = tmp_path / "cwd_dir"
    cwd_file = cwd_dir / "docs" / "sample.pdf"

    for p in (ingest_file, data_file, manifest_file, cwd_file):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"%PDF-1.4\n")

    monkeypatch.chdir(cwd_dir)

    # Precedence: ingest_root > data_dir > manifest_dir > cwd
    assert (
        resolve_document_path("docs/sample.pdf", settings_obj, manifest_dir=manifest_dir)
        == ingest_file.resolve()
    )
    ingest_file.unlink()
    assert (
        resolve_document_path("docs/sample.pdf", settings_obj, manifest_dir=manifest_dir)
        == data_file.resolve()
    )
    data_file.unlink()
    assert (
        resolve_document_path("docs/sample.pdf", settings_obj, manifest_dir=manifest_dir)
        == manifest_file.resolve()
    )
    manifest_file.unlink()
    assert (
        resolve_document_path("docs/sample.pdf", settings_obj, manifest_dir=manifest_dir)
        == cwd_file.resolve()
    )

    # Missing relative file falls back under ingest_root and remains non-existent
    missing_resolved = resolve_document_path("docs/missing.pdf", settings_obj)
    assert missing_resolved == (settings_obj.ingest_root().resolve() / "docs" / "missing.pdf")
    assert not missing_resolved.exists()

    # Empty, null-byte, backslash, and traversal paths raise ValueError
    for bad in ("", "a\x00b.pdf", "a\\b.pdf", "../outside.pdf", "sub/../../outside.pdf", "./a.pdf"):
        with pytest.raises(ValueError):
            resolve_document_path(bad, settings_obj)

    # Absolute path outside the allowed roots is rejected
    outside_abs = (tmp_path / "outside" / "doc.pdf").resolve()
    with pytest.raises(DocumentPathError):
        resolve_document_path(str(outside_abs), settings_obj)
    inside_abs = (settings_obj.data_dir / "doc.pdf").resolve()
    assert resolve_document_path(str(inside_abs), settings_obj) == inside_abs

    # Missing manifest raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_manifest_documents(tmp_path / "no_such.manifest.json", settings_obj)


def test_structured_output_schema_flatness_bounds_and_citation_routing() -> None:
    for schema_cls in (ExtractionOutput, ExtractedFieldOutput, CitationOutput):
        compat_schema = prepare_compat_json_schema(schema_cls)
        assert "$defs" not in compat_schema
        for key in ("anyOf", "oneOf", "allOf"):
            assert key not in compat_schema

    with pytest.raises(ValidationError):
        CitationOutput(page_num=0, token_ids=["p1_t0000"], source_quote="x")
    with pytest.raises(ValidationError):
        CitationOutput(page_num=1, token_ids=["p1_t0000"], source_quote="x", extra_key="nope")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ExtractedFieldOutput(field_path="", value="x")
    with pytest.raises(ValidationError):
        ExtractedFieldOutput(field_path="vendor_name", value="x", scale_factor=0)
    with pytest.raises(ValidationError):
        ExtractedFieldOutput(field_path="vendor_name", value="x", status="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ExtractionOutput(fields=[], unexpected=True)  # type: ignore[call-arg]

    for bad_doc_id in ("abc", "A" * 64, "g" * 64):
        with pytest.raises((ValidationError, DocumentParseError)):
            ManifestEntry(
                doc_id=bad_doc_id,
                doc_type="synthetic_invoice",
                mime_type="application/pdf",
                file_path="doc.pdf",
            )
        with pytest.raises((ValidationError, DocumentParseError)):
            DocumentInput(
                doc_id=bad_doc_id,
                doc_type="synthetic_invoice",
                mime_type="application/pdf",
                file_path=Path("doc.pdf"),
            )

    # Empty token_ids -> NO_CITATION; nonexistent token_id -> TOKEN_MISMATCH;
    # out-of-range page_num -> NO_CITATION
    parsed_doc = _build_parsed_doc([["Acme", "Corp"]])
    custom_spec = DocTypeSpec(
        name="bounds_routing_test",
        schema_version="1.0.0",
        description="Routing test",
        system_prompt="Extract strings.",
        fields=(
            FieldSpec(field_path="f_empty_tokens", value_type="string", description="a"),
            FieldSpec(field_path="f_bad_token", value_type="string", description="b"),
            FieldSpec(field_path="f_bad_page", value_type="string", description="c"),
        ),
    )
    output = ExtractionOutput(
        fields=[
            ExtractedFieldOutput(
                field_path="f_empty_tokens",
                value="Acme",
                citation=CitationOutput(page_num=1, token_ids=[], source_quote="Acme"),
            ),
            ExtractedFieldOutput(
                field_path="f_bad_token",
                value="Acme",
                citation=CitationOutput(page_num=1, token_ids=["p1_t9999"], source_quote="Acme"),
            ),
            ExtractedFieldOutput(
                field_path="f_bad_page",
                value="Acme",
                citation=CitationOutput(page_num=9, token_ids=["p9_t0000"], source_quote="Acme"),
            ),
        ]
    )
    cands, schema_rej = default_output_to_candidates(output, custom_spec)
    assert schema_rej == []
    report = verify_extraction(parsed_doc, cands)
    assert report.verified == []
    reasons = {r.field_path: r.reason_code for r in report.rejected}
    assert reasons == {
        "f_empty_tokens": ReasonCode.NO_CITATION,
        "f_bad_token": ReasonCode.TOKEN_MISMATCH,
        "f_bad_page": ReasonCode.NO_CITATION,
    }
    assert hashlib.sha256(b"x").hexdigest() != _DOC_ID_A
