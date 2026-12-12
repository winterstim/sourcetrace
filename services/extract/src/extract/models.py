from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core_verify.models import (
    ReasonCode,
    RejectedField,
    RotationDeg,
    TokenCitation,
    VerifiedField,
    validate_doc_id,
)
from sourcetrace_platform.runs import RunStatus

_REASON_PRIORITY: dict[ReasonCode, int] = {
    ReasonCode.LLM_ERROR: 1,
    ReasonCode.SCHEMA_INVALID: 1,
    ReasonCode.VALUE_MISMATCH: 2,
    ReasonCode.SCALE_UNVERIFIED: 2,
    ReasonCode.TOKEN_MISMATCH: 3,
    ReasonCode.NO_CITATION: 3,
    ReasonCode.DATE_AMBIGUOUS: 3,
    ReasonCode.OCR_LOW_CONFIDENCE: 3,
    ReasonCode.CITATION_STALE: 4,
    ReasonCode.LLM_REFUSED: 4,
}


def reason_priority(reason_code: ReasonCode) -> int:
    """Return review queue priority (1=highest, 5=lowest) for a rejection reason code."""
    return _REASON_PRIORITY.get(reason_code, 3)


class CitationOutput(BaseModel):
    """Structured token-ID citation returned by an extraction model."""

    model_config = ConfigDict(extra="forbid")

    page_num: int = Field(ge=1)
    token_ids: list[str]
    source_quote: str


class ExtractedFieldOutput(BaseModel):
    """Single extracted or refused field entry returned by an extraction model."""

    model_config = ConfigDict(extra="forbid")

    field_path: str = Field(min_length=1)
    value: str | None = None
    currency: str | None = None
    scale_factor: int = Field(default=1, ge=1)
    scale_citation: CitationOutput | None = None
    status: Literal["extracted", "refused"] = "extracted"
    refusal_reason: str | None = None
    citation: CitationOutput | None = None


class ExtractionOutput(BaseModel):
    """Default flat structured-output envelope for document field extraction."""

    model_config = ConfigDict(extra="forbid")

    fields: list[ExtractedFieldOutput]


class DocumentMetadata(BaseModel):
    """Trusted filing record stored at ingest (SEC EDGAR), never read from document text."""

    model_config = ConfigDict(extra="ignore")

    cik: str | None = None
    accession_number: str | None = None
    form_type: str | None = None
    filing_date: date | None = None
    period_of_report: date | None = None

    def is_empty(self) -> bool:
        return not any((self.cik, self.accession_number, self.form_type, self.filing_date))


class ManifestEntry(BaseModel):
    """Domain-free manifest document entry accepted by extract."""

    model_config = ConfigDict(extra="ignore")

    doc_id: str
    doc_type: str = Field(min_length=1)
    mime_type: str = Field(min_length=1)
    file_path: str = Field(min_length=1)
    locale_hint: str | None = "en_US"
    ground_truth_path: str | None = None
    cik: str | None = None
    accession_number: str | None = None
    form_type: str | None = None
    filing_date: date | None = None
    period_of_report: date | None = None

    @field_validator("doc_id")
    @classmethod
    def _check_doc_id(cls, value: str) -> str:
        return validate_doc_id(value)

    def metadata(self) -> DocumentMetadata | None:
        found = DocumentMetadata(
            cik=self.cik,
            accession_number=self.accession_number,
            form_type=self.form_type,
            filing_date=self.filing_date,
            period_of_report=self.period_of_report,
        )
        return None if found.is_empty() else found


class DocumentManifest(BaseModel):
    """Upstream document manifest file schema."""

    model_config = ConfigDict(extra="ignore")

    run_id: UUID | None = None
    documents: list[ManifestEntry]


class DocumentInput(BaseModel):
    """Resolved document input ready for parsing and extraction."""

    doc_id: str
    doc_type: str = Field(min_length=1)
    mime_type: str = Field(min_length=1)
    file_path: Path
    locale_hint: str | None = "en_US"
    ground_truth_path: Path | None = None
    metadata: DocumentMetadata | None = None
    # Hash of the file on disk when it is not the original (a restored file); None means the
    # file's SHA-256 is expected to equal doc_id.
    file_sha256: str | None = None

    @field_validator("doc_id")
    @classmethod
    def _check_doc_id(cls, value: str) -> str:
        return validate_doc_id(value)

    @field_validator("file_sha256")
    @classmethod
    def _check_file_sha256(cls, value: str | None) -> str | None:
        return None if value is None else validate_doc_id(value)

    @property
    def expected_file_sha256(self) -> str:
        """The hash the file's bytes must have: the recorded one, else doc_id."""
        return self.file_sha256 or self.doc_id


@dataclass(slots=True)
class DocumentPageRecord:
    """Normalized page metadata persisted to extract.document_pages."""

    doc_id: str
    page_num: int
    width_pt: float
    height_pt: float
    rotation_applied: RotationDeg
    ocr_used: bool
    ocr_confidence: float | None
    page_text_preview: str
    tokens_sha256: str
    image_path: str


@dataclass(slots=True)
class ReviewQueueItem:
    """Prioritized review queue entry persisted to extract.review_queue."""

    doc_id: str
    schema_version: str
    field_path: str
    proposed_value: str | float | int | Decimal | None
    proposed_citation: TokenCitation | None
    reason_code: ReasonCode
    reason_detail: str
    priority: int


@dataclass(slots=True)
class DocumentExtractionOutcome:
    """Complete per-document extraction, verification, and accounting outcome."""

    doc_id: str
    doc_type: str
    doc_run_id: UUID
    schema_version: str
    extractor_id: str
    status: RunStatus
    total_fields: int
    verified_fields: list[VerifiedField]
    rejected_fields: list[RejectedField]
    review_items: list[ReviewQueueItem]
    pages: list[DocumentPageRecord]
    ocr_pages: int
    token_input: int
    token_output: int
    cost_usd: Decimal
    duration_ms: int
    started_at: datetime
    finished_at: datetime
    error_detail: str | None = None
    provider_unavailable: bool = False


@dataclass(slots=True)
class ExtractRunSummary:
    """Aggregated summary across all documents processed in one extract run."""

    run_id: UUID
    status: RunStatus
    docs_attempted: int
    docs_succeeded: int
    docs_partial: int
    docs_failed: int
    total_fields: int
    verified_fields: int
    review_fields: int
    refused_fields: int
    ocr_pages: int
    total_pages: int
    token_input: int
    token_output: int
    cost_usd: Decimal
    duration_ms: int
    verified_citation_rate: float
    review_queue_rate: float
    refusal_rate: float
    ocr_page_rate: float
    document_outcomes: list[DocumentExtractionOutcome] = field(default_factory=list)
    docs_skipped: int = 0
    docs_rendered: int = 0


@dataclass(slots=True)
class RevalidationSummary:
    """Result of re-running the deterministic verifier over stored verified values."""

    docs_checked: int = 0
    docs_failed: int = 0
    docs_skipped: int = 0
    values_total: int = 0
    values_skipped: int = 0
    values_checked: int = 0
    values_kept: int = 0
    values_demoted: int = 0
    values_stale: int = 0
    demoted_by_reason: dict[str, int] = field(default_factory=dict)
    dry_run: bool = False


@dataclass(slots=True)
class ExtractStatusReport:
    """Read-only status snapshot of persisted extraction state."""

    total_runs: int
    runs_by_status: dict[str, int]
    verified_extractions: int
    pending_review_items: int
    review_by_reason: dict[str, int]
    registered_doc_types: tuple[str, ...]
