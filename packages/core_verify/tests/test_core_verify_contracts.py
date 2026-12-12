import ast
import inspect
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

import core_verify
from core_verify import (
    FieldCandidate,
    NormalizedNumeric,
    PageToken,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    RejectedField,
    TokenCitation,
    VerificationReport,
    VerifiedField,
    make_token_id,
    parse_document,
    verify_extraction,
)


def test_contract_reason_codes_match_spec() -> None:
    expected = {
        "NO_CITATION",
        "TOKEN_MISMATCH",
        "VALUE_MISMATCH",
        "DATE_AMBIGUOUS",
        "OCR_LOW_CONFIDENCE",
        "SCALE_UNVERIFIED",
        "LLM_REFUSED",
        "LLM_ERROR",
        "SCHEMA_INVALID",
        "CITATION_STALE",
    }
    actual = {code.value for code in ReasonCode}
    assert actual == expected
    assert "BBOX_MISMATCH" not in actual


def test_contract_public_signatures() -> None:
    parse_sig = inspect.signature(parse_document)
    parse_params = list(parse_sig.parameters.keys())
    assert parse_params[:3] == ["file_path", "doc_id", "render_png_dir"]
    assert parse_sig.parameters["render_png_dir"].default is None
    assert parse_sig.return_annotation is ParsedDocument

    verify_sig = inspect.signature(verify_extraction)
    verify_params = list(verify_sig.parameters.keys())
    assert verify_params == ["parsed_doc", "candidates", "locale_hint"]
    assert verify_sig.parameters["locale_hint"].default is None
    assert verify_sig.return_annotation is VerificationReport

    assert hasattr(core_verify, "format_page_tokens")
    assert make_token_id(3, 412) == "p3_t0412"


def test_contract_model_schemas_match_spec() -> None:
    assert set(TokenCitation.model_fields.keys()) == {"page_num", "token_ids", "source_quote"}
    assert set(FieldCandidate.model_fields.keys()) == {
        "field_path",
        "value",
        "value_type",
        "currency",
        "scale_factor",
        "scale_citation",
        "status",
        "refusal_reason",
        "citation",
    }
    assert set(VerificationReport.model_fields.keys()) == {"verified", "rejected"}
    assert set(VerifiedField.model_fields.keys()) == {
        "field_path",
        "value_raw",
        "value_normalized",
        "value_type",
        "currency",
        "scale_factor",
        "page_num",
        "token_ids",
        "bbox_norm",
        "source_quote",
        "match_method",
        "match_score",
        "provenance",
        "provenance_detail",
        "bbox_precision",
    }
    assert set(RejectedField.model_fields.keys()) == {
        "field_path",
        "proposed_value",
        "proposed_citation",
        "reason_code",
        "reason_detail",
    }
    assert set(NormalizedNumeric.model_fields.keys()) == {
        "amount_minor_units",
        "currency",
        "scale_factor",
        "raw_numeric",
    }
    assert set(ParsedDocument.model_fields.keys()) == {
        "doc_id",
        "mime_type",
        "page_count",
        "pages",
        "cache_path",
    }
    assert set(ParsedPage.model_fields.keys()) == {
        "page_num",
        "width_pt",
        "height_pt",
        "rotation_applied",
        "ocr_used",
        "ocr_confidence",
        "text",
        "tokens",
        "tables",
        "tokens_sha256",
        "image_path",
        "table_layouts",
        "bbox_precision",
    }


def test_contract_bbox_norm_and_page_validation() -> None:
    with pytest.raises(ValidationError):
        PageToken(token_id="p1_t0000", text="bad", bbox_norm=(0.5, 0.1, 0.5, 0.2))
    with pytest.raises(ValidationError):
        PageToken(token_id="p1_t0000", text="bad", bbox_norm=(-0.1, 0.1, 0.2, 0.2))
    with pytest.raises(ValidationError):
        PageToken(token_id="p1_t0000", text="bad", bbox_norm=(0.1, 0.1, 1.1, 0.2))
    with pytest.raises(ValidationError):
        VerifiedField(
            field_path="x",
            value_raw="a",
            value_normalized="a",
            value_type="string",
            page_num=1,
            token_ids=["p1_t0000"],
            bbox_norm=(0.2, 0.2, 0.1, 0.3),
            source_quote="a",
            match_method="exact",
            match_score=100.0,
        )
    with pytest.raises(ValidationError):
        ParsedPage(
            page_num=1,
            width_pt=612.0,
            height_pt=792.0,
            rotation_applied=45,  # type: ignore[arg-type]
            ocr_used=False,
            ocr_confidence=None,
            text="",
            tokens=[],
            tables=[],
            tokens_sha256="0" * 64,
        )

    valid_p1 = ParsedPage(
        page_num=1,
        width_pt=612.0,
        height_pt=792.0,
        rotation_applied=0,
        ocr_used=False,
        ocr_confidence=None,
        text="",
        tokens=[],
        tables=[],
        tokens_sha256="0" * 64,
    )
    dup_p1 = valid_p1.model_copy()
    with pytest.raises(ValidationError):
        ParsedDocument(
            doc_id="0" * 64,
            mime_type="application/pdf",
            page_count=2,
            pages=[valid_p1],
        )
    with pytest.raises(ValidationError):
        ParsedDocument(
            doc_id="0" * 64,
            mime_type="application/pdf",
            page_count=2,
            pages=[valid_p1, dup_p1],
        )


def test_contract_core_verify_is_domain_db_and_llm_free() -> None:
    pkg_root = Path(__file__).resolve().parents[1]
    src_dir = pkg_root / "src" / "core_verify"

    pyproject_data = tomllib.loads((pkg_root / "pyproject.toml").read_text(encoding="utf-8"))
    deps = [d.lower() for d in pyproject_data["project"]["dependencies"]]
    forbidden_deps = (
        "psycopg",
        "duckdb",
        "sqlalchemy",
        "openai",
        "anthropic",
        "google-genai",
        "httpx",
        "sourcetrace-platform",
        "platform",
    )
    for dep in deps:
        for forbidden in forbidden_deps:
            assert forbidden not in dep, f"Forbidden dependency {dep!r} in pyproject.toml"

    forbidden_imports = {
        "psycopg",
        "psycopg_pool",
        "duckdb",
        "sqlalchemy",
        "openai",
        "anthropic",
        "google",
        "httpx",
        "sourcetrace_platform",
        "fitz",
    }
    forbidden_terms = (
        "invoice",
        "filing",
        "company",
        "edgar",
        "companies_house",
        "psycopg",
        "openai",
        "anthropic",
        "google.genai",
        "fitz",
    )
    for py_file in src_dir.glob("*.py"):
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod not in forbidden_imports, (
                        f"Forbidden import {alias.name!r} in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                assert root_mod not in forbidden_imports, (
                    f"Forbidden import {node.module!r} in {py_file.name}"
                )

        content = source.lower()
        for term in forbidden_terms:
            assert term not in content, f"Forbidden term {term!r} found in {py_file.name}"


def _metadata_field(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "field_path": "cik",
        "value_raw": "0000320193",
        "value_normalized": "0000320193",
        "value_type": "string",
        "page_num": 1,
        "token_ids": [],
        "bbox_norm": (0.0, 0.0, 1.0, 1.0),
        "source_quote": "SEC EDGAR metadata",
        "match_method": "exact",
        "match_score": 100.0,
        "provenance": "metadata",
        "provenance_detail": "SEC EDGAR metadata (form 10-Q)",
    }
    base.update(overrides)
    return base


def test_metadata_provenance_needs_a_named_source_and_no_tokens() -> None:
    from core_verify import VerifiedField

    field = VerifiedField.model_validate(_metadata_field())
    assert field.provenance == "metadata"
    for bad in (
        {"provenance_detail": None},
        {"provenance_detail": "  "},
        {"token_ids": ["p1_t0000"]},
        {"value_type": "currency"},
        {"value_type": "number"},
    ):
        with pytest.raises(ValueError):
            VerifiedField.model_validate(_metadata_field(**bad))


def test_document_provenance_is_the_default() -> None:
    from core_verify import VerifiedField

    field = VerifiedField.model_validate(
        _metadata_field(provenance="document", provenance_detail=None, token_ids=["p1_t0000"])
    )
    assert field.provenance == "document"
