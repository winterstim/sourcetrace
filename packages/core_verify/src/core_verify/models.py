import re
from decimal import Decimal
from enum import StrEnum
from typing import Literal, Self, get_args

from pydantic import BaseModel, Field, field_validator, model_validator

BBoxNorm = tuple[float, float, float, float]
ValueType = Literal["number", "currency", "date", "string"]
Provenance = Literal["document", "metadata"]
RotationDeg = Literal[0, 90, 180, 270]
BBoxPrecision = Literal["token", "line"]

VALID_VALUE_TYPES: frozenset[str] = frozenset(get_args(ValueType))
_DOC_ID_RE = re.compile(r"\A[0-9a-f]{64}\Z")


class DocumentParseError(ValueError):
    """Raised when a source document is missing, empty, unreadable, or invalid."""


def validate_doc_id(doc_id: str) -> str:
    """Validate that doc_id is a 64-character lowercase hexadecimal SHA-256 string."""
    if not _DOC_ID_RE.match(doc_id):
        raise DocumentParseError(
            f"doc_id must be a 64-character lowercase hex string, got {doc_id!r}"
        )
    return doc_id


class ReasonCode(StrEnum):
    """Deterministic verification and extraction rejection codes."""

    NO_CITATION = "NO_CITATION"
    TOKEN_MISMATCH = "TOKEN_MISMATCH"
    VALUE_MISMATCH = "VALUE_MISMATCH"
    DATE_AMBIGUOUS = "DATE_AMBIGUOUS"
    OCR_LOW_CONFIDENCE = "OCR_LOW_CONFIDENCE"
    SCALE_UNVERIFIED = "SCALE_UNVERIFIED"
    LLM_REFUSED = "LLM_REFUSED"
    LLM_ERROR = "LLM_ERROR"
    SCHEMA_INVALID = "SCHEMA_INVALID"
    CITATION_STALE = "CITATION_STALE"


def _validate_bbox_norm(bbox: BBoxNorm) -> BBoxNorm:
    x0, y0, x1, y1 = bbox
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(
            f"bbox_norm must satisfy 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0, got {bbox}"
        )
    return bbox


class PageToken(BaseModel):
    """Single word token on a parsed document page with upright normalized coordinates."""

    token_id: str
    text: str
    bbox_norm: BBoxNorm

    @field_validator("bbox_norm")
    @classmethod
    def _check_bbox(cls, value: BBoxNorm) -> BBoxNorm:
        return _validate_bbox_norm(value)


class TableLayout(BaseModel):
    """Exact token geometry of one entry of ``ParsedPage.tables``.

    ``start`` and ``end`` are the table's token indexes (end exclusive). ``cells`` mirrors the
    table's rows: each cell is ``(first_token, end_token, column, column_span)`` with token
    indexes into ``ParsedPage.tokens`` (end exclusive) and a grid column that is -1 when the
    table uses row spans and columns cannot be trusted.
    """

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    cells: list[list[tuple[int, int, int, int]]]


class ParsedPage(BaseModel):
    """Parsed representation of a single page in upright display coordinates."""

    page_num: int = Field(ge=1)
    width_pt: float = Field(gt=0.0)
    height_pt: float = Field(gt=0.0)
    rotation_applied: RotationDeg
    ocr_used: bool
    ocr_confidence: float | None = None
    text: str
    tokens: list[PageToken]
    tables: list[list[list[str]]]
    tokens_sha256: str
    image_path: str | None = None
    table_layouts: list[TableLayout] | None = None
    # "token": every token box lies on the glyphs of that word. "line": boxes only locate the
    # line. Pages cached before boxes were exact carry no value, which reads as "line".
    bbox_precision: BBoxPrecision = "line"


class ParsedDocument(BaseModel):
    """Parsed document containing upright pages, tokens, and optional cache path."""

    doc_id: str
    mime_type: str
    page_count: int = Field(ge=1)
    pages: list[ParsedPage]
    cache_path: str | None = None

    @field_validator("doc_id")
    @classmethod
    def _check_doc_id(cls, value: str) -> str:
        return validate_doc_id(value)

    @model_validator(mode="after")
    def _check_pages_consistency(self) -> Self:
        if len(self.pages) != self.page_count:
            raise ValueError(
                f"page_count ({self.page_count}) does not match len(pages) ({len(self.pages)})"
            )
        expected_nums = list(range(1, self.page_count + 1))
        actual_nums = [p.page_num for p in self.pages]
        if actual_nums != expected_nums:
            raise ValueError(
                f"pages must be numbered sequentially {expected_nums}, got {actual_nums}"
            )
        return self


class TokenCitation(BaseModel):
    """Model-supplied citation referencing stable page token IDs and a source quote."""

    page_num: int = Field(ge=1)
    token_ids: list[str]
    source_quote: str


class FieldCandidate(BaseModel):
    """Candidate field extraction proposed by an extractor for verification."""

    field_path: str
    value: str | float | int | Decimal | None = None
    value_type: ValueType
    currency: str | None = None
    scale_factor: int = 1
    scale_citation: TokenCitation | None = None
    status: Literal["extracted", "refused"] = "extracted"
    refusal_reason: str | None = None
    citation: TokenCitation | None = None


class NormalizedNumeric(BaseModel):
    """Canonical normalized payload for verified numeric and currency fields."""

    amount_minor_units: int
    currency: str | None = None
    scale_factor: int = 1
    raw_numeric: str


class VerifiedField(BaseModel):
    """Deterministically verified extraction with derived upright bounding box."""

    field_path: str
    value_raw: str
    value_normalized: NormalizedNumeric | str
    value_type: ValueType
    currency: str | None = None
    scale_factor: int = 1
    page_num: int = Field(ge=1)
    token_ids: list[str]
    bbox_norm: BBoxNorm
    source_quote: str
    match_method: Literal["exact", "normalized", "ocr_fuzzy"]
    match_score: float
    provenance: Provenance = "document"
    provenance_detail: str | None = None
    bbox_precision: BBoxPrecision = "line"

    @field_validator("bbox_norm")
    @classmethod
    def _check_bbox(cls, value: BBoxNorm) -> BBoxNorm:
        return _validate_bbox_norm(value)

    @model_validator(mode="after")
    def _check_provenance(self) -> Self:
        """A metadata value names its source and points at no document tokens.

        ``page_num`` and ``bbox_norm`` of such a value are placeholders, never a location.
        """
        if self.provenance == "metadata":
            if not self.provenance_detail or not self.provenance_detail.strip():
                raise ValueError("metadata provenance requires provenance_detail")
            if self.token_ids:
                raise ValueError("metadata provenance cannot cite document tokens")
            if self.value_type in ("number", "currency"):
                raise ValueError("numeric values cannot come from metadata")
        return self


class RejectedField(BaseModel):
    """Candidate field that failed deterministic verification or was refused."""

    field_path: str
    proposed_value: str | float | int | Decimal | None = None
    proposed_citation: TokenCitation | None = None
    reason_code: ReasonCode
    reason_detail: str


class VerificationReport(BaseModel):
    """Outcome of running deterministic verification across all candidate fields."""

    verified: list[VerifiedField]
    rejected: list[RejectedField]
