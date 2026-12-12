"""Fields answered by the stored EDGAR filing record are not asked from the model."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from test_chunked_extraction import (
    _DOC_ID,
    _RUN_ID,
    _honest_model,
    _install,
    _long_filing,
    _requested,
    _response,
    _settings,
)

from core_verify import ParsedDocument
from extract import engine
from extract.config import ExtractSettings
from extract.doc_types import get_doc_type
from extract.doc_types.base import FieldSpec
from extract.metadata import metadata_fields
from extract.models import (
    DocumentInput,
    DocumentMetadata,
    ExtractedFieldOutput,
    ExtractionOutput,
    ManifestEntry,
)
from extract.store import load_manifest_documents
from llm_adapter import LLMRequest, LLMResponse

_METADATA = DocumentMetadata(
    cik="900001",
    accession_number="0000900001-26-000010",
    form_type="10-K",
    filing_date=date(2026, 2, 24),
)


def _doc(metadata: DocumentMetadata | None) -> DocumentInput:
    return DocumentInput(
        doc_id=_DOC_ID,
        doc_type="sec_filing",
        mime_type="text/html",
        file_path=Path("unused.html"),
        metadata=metadata,
    )


def _short() -> ParsedDocument:
    return _long_filing(page_count=3, statements=(2, 3))


def test_metadata_fills_cik_and_filing_date_with_a_named_source() -> None:
    spec = get_doc_type("sec_filing")
    filled, remaining = metadata_fields(spec, _METADATA)
    by_path = {f.field_path: f for f in filled}
    assert set(by_path) == {"cik", "filing_date"}
    assert by_path["cik"].value_raw == "0000900001"
    assert by_path["filing_date"].value_normalized == "2026-02-24"
    for field in filled:
        assert field.provenance == "metadata" and field.token_ids == []
        assert "SEC EDGAR metadata" in (field.provenance_detail or "")
        assert "0000900001-26-000010" in (field.provenance_detail or "")
    assert {f.field_path for f in remaining} == {
        "company_name",
        "total_revenue",
        "operating_income",
        "cash_equivalents",
    }


@pytest.mark.parametrize("cik", ["abc", "", "00000000000", "0", "12345678901", "1 2"])
def test_invalid_metadata_cik_is_left_to_the_model(cik: str) -> None:
    spec = get_doc_type("sec_filing")
    filled, remaining = metadata_fields(spec, DocumentMetadata(cik=cik))
    assert filled == []
    assert "cik" in {f.field_path for f in remaining}


def test_no_metadata_leaves_every_field_to_the_model() -> None:
    spec = get_doc_type("sec_filing")
    assert metadata_fields(spec, None) == ([], spec.fields)


def test_numeric_fields_can_never_come_from_metadata() -> None:
    with pytest.raises(ValueError, match="only string and date"):
        FieldSpec(
            field_path="total_revenue",
            value_type="currency",
            description="x",
            metadata_key="cik",
        )
    spec = get_doc_type("sec_filing")
    assert all(
        f.metadata_key is None for f in spec.fields if f.value_type in ("number", "currency")
    )


@pytest.mark.parametrize("pages", [3, 40])
def test_engine_does_not_ask_for_metadata_fields_and_verifies_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pages: int
) -> None:
    parsed = _long_filing(page_count=pages, statements=(2, 3) if pages == 3 else (22, 31))
    seen = _install(monkeypatch, parsed, _honest_model)
    outcome = engine.extract_document(_doc(_METADATA), run_id=_RUN_ID, settings=_settings(tmp_path))
    asked = {path for request in seen for path in _requested(request)}
    assert asked and not asked & {"cik", "filing_date"}
    by_path = {f.field_path: f for f in outcome.verified_fields}
    assert by_path["cik"].provenance == "metadata"
    assert by_path["filing_date"].value_raw == "2026-02-24"
    # Numeric values still come from cited document tokens.
    revenue = by_path["total_revenue"]
    assert revenue.provenance == "document" and revenue.token_ids
    assert not any(r.field_path in {"cik", "filing_date"} for r in outcome.rejected_fields)
    assert outcome.status == "completed"
    assert outcome.total_fields == len(outcome.verified_fields) + len(outcome.review_items)


def test_engine_still_asks_when_the_record_has_no_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _install(monkeypatch, _short(), _honest_model)
    outcome = engine.extract_document(_doc(None), run_id=_RUN_ID, settings=_settings(tmp_path))
    assert {"cik", "filing_date"} <= {p for r in seen for p in _requested(r)}
    assert all(f.provenance == "document" for f in outcome.verified_fields)


def test_a_model_that_answers_a_metadata_field_anyway_cannot_overrule_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def rude(request: LLMRequest[Any], **kw: object) -> LLMResponse[Any]:
        honest = _honest_model(request, **kw)
        extra = ExtractedFieldOutput(
            field_path="cik", status="refused", refusal_reason="not stated in the document"
        )
        return _response(request, ExtractionOutput(fields=[*honest.parsed.fields, extra]))

    _install(monkeypatch, _short(), rude)
    outcome = engine.extract_document(_doc(_METADATA), run_id=_RUN_ID, settings=_settings(tmp_path))
    assert "cik" in {f.field_path for f in outcome.verified_fields}
    assert all(r.field_path != "cik" for r in outcome.rejected_fields)
    assert all(i.field_path != "cik" for i in outcome.review_items)


def test_provider_failure_keeps_metadata_fields_and_marks_the_document_partial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm_adapter import RateLimitError

    def failing(request: LLMRequest[Any], **_: object) -> LLMResponse[Any]:
        raise RateLimitError("slow down")

    _install(monkeypatch, _short(), failing)
    outcome = engine.extract_document(_doc(_METADATA), run_id=_RUN_ID, settings=_settings(tmp_path))
    assert {f.field_path for f in outcome.verified_fields} == {"cik", "filing_date"}
    assert outcome.status == "partial"
    assert {i.field_path for i in outcome.review_items}.isdisjoint({"cik", "filing_date"})


def test_manifest_entries_carry_the_filing_record(tmp_path: Path) -> None:
    settings: ExtractSettings = _settings(tmp_path)
    html = tmp_path / "doc.html"
    html.write_text("<html></html>", encoding="utf-8")
    entry = {
        "doc_id": _DOC_ID,
        "doc_type": "sec_filing",
        "mime_type": "text/html",
        "file_path": str(html),
        "cik": "0000900001",
        "accession_number": "0000900001-26-000010",
        "form_type": "10-K",
        "filing_date": "2026-02-24",
    }
    plain = {
        k: v
        for k, v in entry.items()
        if k not in {"cik", "accession_number", "form_type", "filing_date"}
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents": [entry]}), encoding="utf-8")
    (doc,) = load_manifest_documents(manifest, settings)
    assert doc.metadata == DocumentMetadata(
        cik="0000900001",
        accession_number="0000900001-26-000010",
        form_type="10-K",
        filing_date=date(2026, 2, 24),
    )
    assert ManifestEntry.model_validate(plain).metadata() is None
