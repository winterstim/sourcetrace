import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import PurePosixPath
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

BBoxNorm = tuple[float, float, float, float]
DocType = Literal["sec_filing", "synthetic_invoice"]
MimeType = Literal["text/html", "application/pdf"]
DocSource = Literal["edgar", "synthetic_invoice", "all"]
RunStatus = Literal["running", "completed", "partial", "failed"]
ValueType = Literal["number", "currency", "date", "string"]
RotationDeg = Literal[0, 90, 180, 270]
DocumentOutcome = Literal["inserted", "deduplicated", "failed"]

_DOC_ID_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def validate_doc_id(doc_id: str) -> str:
    """Validate that doc_id is a 64-character lowercase SHA-256 hex digest."""
    if not _DOC_ID_RE.match(doc_id):
        raise ValueError(f"doc_id must be a 64-character lowercase hex string, got {doc_id!r}")
    return doc_id


def validate_bbox_norm(bbox: BBoxNorm) -> BBoxNorm:
    """Validate normalized upright bounding box coordinates in [0.0, 1.0]."""
    x0, y0, x1, y1 = bbox
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(
            f"bbox_norm must satisfy 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0, got {bbox}"
        )
    return bbox


def validate_relative_dir(rel_dir: str) -> str:
    """Validate that relative_dir is a clean relative POSIX path without traversal."""
    if not rel_dir or "\x00" in rel_dir or "\\" in rel_dir:
        raise ValueError(f"Invalid relative_dir: {rel_dir!r}")
    if rel_dir.startswith("/"):
        raise ValueError(f"relative_dir must be relative, got {rel_dir!r}")
    raw_parts = rel_dir.split("/")
    posix = PurePosixPath(rel_dir)
    if (
        posix.is_absolute()
        or not posix.parts
        or any(part in ("", ".", "..") for part in raw_parts)
        or any(part in ("", ".", "..") for part in posix.parts)
    ):
        raise ValueError(f"relative_dir contains disallowed path segments: {rel_dir!r}")
    return posix.as_posix()


class DegradationProfile(BaseModel):
    """Scan degradation parameters applied to a synthetic document."""

    dpi: int = Field(ge=72, le=600)
    rotation_deg: RotationDeg
    noise_sigma: float = Field(ge=0.0)


class ExpectedFieldTruth(BaseModel):
    """Ground-truth value and upright bounding box for one document field."""

    value: str | float | int
    value_type: ValueType
    currency: str | None = None
    page_num: int = Field(ge=1)
    bbox_norm: BBoxNorm

    @field_validator("bbox_norm")
    @classmethod
    def _check_bbox(cls, value: BBoxNorm) -> BBoxNorm:
        return validate_bbox_norm(value)


class DocumentTruth(BaseModel):
    """Schema for committed and generated .truth.json sidecar files."""

    doc_id: str
    seed: int
    template_id: str
    locale_hint: str
    currency: str
    date_format: str
    degradation: DegradationProfile
    expected_fields: dict[str, ExpectedFieldTruth]

    @field_validator("doc_id")
    @classmethod
    def _check_doc_id(cls, value: str) -> str:
        return validate_doc_id(value)


class ManifestDocument(BaseModel):
    """Single document entry in an ingest-docs run manifest."""

    doc_id: str
    doc_type: DocType
    mime_type: MimeType
    file_path: str
    byte_size: int = Field(gt=0)
    page_count: int = Field(ge=1)
    locale_hint: str = "en_US"
    ground_truth_path: str | None = None
    source_uri: str | None = None
    cik: str | None = None
    accession_number: str | None = None
    form_type: str | None = None
    filing_date: date | None = None

    @field_validator("doc_id")
    @classmethod
    def _check_doc_id(cls, value: str) -> str:
        return validate_doc_id(value)


class IngestManifest(BaseModel):
    """Run manifest written to manifests/{run_id}.manifest.json and latest.manifest.json."""

    run_id: UUID
    doc_source: DocSource
    status: RunStatus
    seed: int | None = None
    generated_at: datetime
    documents: list[ManifestDocument]


class QuarantineRecord(BaseModel):
    """Metadata written to quarantine/{run_id}/{filename}.err.json for invalid payloads."""

    run_id: UUID
    source_uri: str
    doc_type: DocType
    mime_type: MimeType
    filename: str
    error_type: str
    error_detail: str
    byte_size: int = Field(ge=0)
    quarantined_at: datetime


class SourceItem(BaseModel):
    """Document payload and metadata produced by a registered source fetcher."""

    doc_type: DocType
    mime_type: MimeType
    raw_bytes: bytes
    source_uri: str
    filename: str
    locale_hint: str = "en_US"
    relative_dir: str
    cik: str | None = None
    accession_number: str | None = None
    form_type: str | None = None
    filing_date: date | None = None
    template_id: str | None = None
    synthetic_seed: int | None = None
    degradation_profile: DegradationProfile | None = None
    truth: DocumentTruth | None = None

    @field_validator("relative_dir")
    @classmethod
    def _check_relative_dir(cls, value: str) -> str:
        return validate_relative_dir(value)


@dataclass(slots=True)
class SourceRequest:
    """Parameters passed to registered source fetchers."""

    seed: int = 42
    ciks: tuple[str, ...] = ()
    synthetic_count: int = 5
    edgar_forms: tuple[str, ...] = ("10-K", "10-Q")
    edgar_max_per_cik: int = 2


@dataclass(slots=True)
class SourceBatch:
    """Result batch returned by a source fetcher."""

    items: list[SourceItem] = field(default_factory=list)
    halted: bool = False
    halt_reason: str | None = None
    requests_made: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass(slots=True)
class StoredDocumentRecord:
    """Authoritative metadata for a persisted or deduplicated document row."""

    doc_id: str
    doc_type: DocType
    mime_type: MimeType
    file_path: str
    byte_size: int
    page_count: int
    locale_hint: str
    ground_truth_path: str | None
    source_uri: str
    outcome: DocumentOutcome
    cik: str | None = None
    accession_number: str | None = None
    form_type: str | None = None
    filing_date: date | None = None


@dataclass(slots=True)
class IngestRunResult:
    """Summary of an ingest-docs execution."""

    run_id: UUID
    doc_source: DocSource
    status: RunStatus
    docs_attempted: int
    docs_ingested: int
    docs_skipped_duplicate: int
    docs_failed: int
    edgar_requests_total: int
    avg_req_per_sec: float
    run_duration_ms: int
    manifest_path: str | None
    latest_manifest_path: str | None
    manifest: IngestManifest
    dry_run: bool = False
