"""Fields filled from the trusted filing record stored at ingest, not asked from the model."""

from core_verify import VerifiedField
from extract.doc_types.base import DocTypeSpec, FieldSpec
from extract.models import DocumentMetadata

_SOURCE_LABEL = "SEC EDGAR metadata"
_CIK_DIGITS = 10


def _normalized_cik(raw: str | None) -> str | None:
    if raw is None:
        return None
    digits = raw.strip()
    if not digits.isascii() or not digits.isdigit() or len(digits) > _CIK_DIGITS:
        return None
    if int(digits) == 0:
        return None
    return digits.zfill(_CIK_DIGITS)


def _metadata_value(key: str, metadata: DocumentMetadata) -> str | None:
    if key == "cik":
        return _normalized_cik(metadata.cik)
    if key == "filing_date":
        return None if metadata.filing_date is None else metadata.filing_date.isoformat()
    return None


def _detail(metadata: DocumentMetadata) -> str:
    parts = [
        f"accession {metadata.accession_number}" if metadata.accession_number else "",
        f"form {metadata.form_type}" if metadata.form_type else "",
    ]
    extra = ", ".join(part for part in parts if part)
    return f"{_SOURCE_LABEL} ({extra})" if extra else _SOURCE_LABEL


def metadata_fields(
    spec: DocTypeSpec, metadata: DocumentMetadata | None
) -> tuple[list[VerifiedField], tuple[FieldSpec, ...]]:
    """Split a document type's fields into metadata-provided values and fields left to the model.

    Only string and date fields that declare a ``metadata_key`` can be filled this way, and
    only when the stored record has a valid value; numeric values never come from here.
    """
    if metadata is None:
        return [], spec.fields
    filled: list[VerifiedField] = []
    remaining: list[FieldSpec] = []
    detail = _detail(metadata)
    for field_spec in spec.fields:
        value = (
            _metadata_value(field_spec.metadata_key, metadata)
            if field_spec.metadata_key is not None
            else None
        )
        if value is None:
            remaining.append(field_spec)
            continue
        filled.append(
            VerifiedField(
                field_path=field_spec.field_path,
                value_raw=value,
                value_normalized=value,
                value_type=field_spec.value_type,
                page_num=1,
                token_ids=[],
                bbox_norm=(0.0, 0.0, 1.0, 1.0),
                source_quote=detail,
                match_method="exact",
                match_score=100.0,
                provenance="metadata",
                provenance_detail=detail,
            )
        )
    return filled, tuple(remaining)
