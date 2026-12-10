from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core_verify.models import (
    BBoxNorm,
    ValueType,
    VerifiedField,
    validate_doc_id,
)

BillingMode = Literal["subscription", "api"]
DocResultStatus = Literal["verified", "refused", "timeout", "error"]
SubmissionStatus = Literal["accepted", "refused", "refused_limit_reached"]
RunStatus = Literal["running", "completed", "partial", "failed"]


class ExpectedFieldSpec(BaseModel):
    """Ground-truth specification for a single benchmark field."""

    model_config = ConfigDict(extra="forbid")

    value: str | float | int
    value_type: ValueType
    currency: str | None = None
    page_num: int = Field(ge=1)
    bbox_norm: BBoxNorm

    @field_validator("bbox_norm")
    @classmethod
    def _check_bbox(cls, value: BBoxNorm) -> BBoxNorm:
        x0, y0, x1, y1 = value
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError(f"bbox_norm must satisfy 0<=x0<x1<=1 and 0<=y0<y1<=1, got {value}")
        return value


class ManifestDocument(BaseModel):
    """Single document entry inside a benchmark manifest."""

    model_config = ConfigDict(extra="ignore")

    doc_id: str
    doc_type: str = Field(min_length=1)
    mime_type: str = Field(min_length=1)
    file_path: str = Field(min_length=1)
    byte_size: int | None = Field(default=None, ge=1)
    page_count: int = Field(ge=1)
    locale_hint: str = "en_US"
    ground_truth_path: str | None = None
    expected_fields: dict[str, ExpectedFieldSpec] = Field(default_factory=dict)
    scale_fields: list[str] = Field(default_factory=list)

    @field_validator("doc_id")
    @classmethod
    def _check_doc_id(cls, value: str) -> str:
        return validate_doc_id(value)


class BenchmarkManifest(BaseModel):
    """Loaded golden benchmark manifest describing documents and expected fields."""

    model_config = ConfigDict(extra="ignore")

    golden_set_id: str = Field(default="v1.0", min_length=1)
    documents: list[ManifestDocument] = Field(min_length=1)


class TruthSidecar(BaseModel):
    """Ground-truth sidecar payload for a document."""

    model_config = ConfigDict(extra="ignore")

    doc_id: str
    locale_hint: str | None = None
    expected_fields: dict[str, ExpectedFieldSpec]

    @field_validator("doc_id")
    @classmethod
    def _check_doc_id(cls, value: str) -> str:
        return validate_doc_id(value)


class DocumentMetadataOut(BaseModel):
    """MCP response payload for get_document without host filesystem paths."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    doc_type: str
    page_count: int = Field(ge=1)
    locale_hint: str


class PageTokenOut(BaseModel):
    """Single word token exposed by get_page."""

    model_config = ConfigDict(extra="forbid")

    token_id: str
    text: str
    bbox_norm: BBoxNorm


class PageContentOut(BaseModel):
    """MCP response payload for get_page with token-indexed text and safe PNG metadata."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    page_num: int = Field(ge=1)
    width_pt: float = Field(gt=0.0)
    height_pt: float = Field(gt=0.0)
    rotation_applied: int
    ocr_used: bool
    image_filename: str | None = None
    text: str
    tokens: list[PageTokenOut]
    tables: list[list[list[str]]]


class SearchMatchOut(BaseModel):
    """Single search hit returned by search_text."""

    model_config = ConfigDict(extra="forbid")

    page_num: int = Field(ge=1)
    token_id: str
    token_ids: list[str]
    snippet: str
    bbox_norm: BBoxNorm


class SearchTextOut(BaseModel):
    """MCP response payload for search_text."""

    model_config = ConfigDict(extra="forbid")

    matches: list[SearchMatchOut]


class SubmissionFailureOut(BaseModel):
    """Actionable failure feedback returned when submit_extraction refuses a field."""

    model_config = ConfigDict(extra="forbid")

    field_path: str
    reason_code: str
    detail: str


class SubmitExtractionOut(BaseModel):
    """MCP response payload for submit_extraction."""

    model_config = ConfigDict(extra="forbid")

    status: SubmissionStatus
    verified_fields: list[str]
    failures: list[SubmissionFailureOut]
    refusal_count: int = Field(ge=0)
    remaining_attempts: int = Field(ge=0)


class ToolEventRecord(BaseModel):
    """Recorded MCP tool invocation event for a document session."""

    model_config = ConfigDict(extra="forbid")

    seq: int = Field(ge=1)
    tool_name: str
    accepted: bool | None = None
    reason_code: str | None = None
    duration_ms: int = Field(ge=0)


class DocSessionSnapshot(BaseModel):
    """Serialized state snapshot written by the MCP server for harness consumption."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    status: Literal["pending", "verified", "refused"] = "pending"
    attempts: int = Field(ge=0)
    refusal_count: int = Field(ge=0)
    total_submitted_candidates: int = Field(ge=0)
    total_verified_candidates: int = Field(ge=0)
    verified_fields: list[VerifiedField] = Field(default_factory=list)
    tool_events: list[ToolEventRecord] = Field(default_factory=list)
    last_failures: list[SubmissionFailureOut] = Field(default_factory=list)


class FieldScore(BaseModel):
    """Deterministic comparison score for one expected field."""

    model_config = ConfigDict(extra="forbid")

    field_path: str
    expected_value: str
    submitted_value: str | None = None
    value_matched: bool
    page_matched: bool
    matched: bool
    iou: float = Field(ge=0.0, le=1.0)
    verified: bool


class DocScore(BaseModel):
    """Deterministic benchmark score and telemetry for a single document."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    doc_type: str
    status: DocResultStatus
    attempts: int = Field(ge=0)
    refusal_count: int = Field(ge=0)
    expected_field_count: int = Field(ge=0)
    matched_field_count: int = Field(ge=0)
    accuracy_score: float = Field(ge=0.0, le=1.0)
    verified_citation_rate: float = Field(ge=0.0, le=1.0)
    submitted_candidate_count: int | None = Field(default=None, ge=0)
    verified_candidate_count: int | None = Field(default=None, ge=0)
    model_id: str | None = None
    requested_model_id: str | None = None
    mean_iou: float = Field(ge=0.0, le=1.0)
    latency_ms: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: Decimal = Field(default=Decimal("0"), max_digits=10, decimal_places=6)
    tool_call_count: int = Field(ge=0)
    field_scores: list[FieldScore] = Field(default_factory=list)
    verified_fields: list[VerifiedField] = Field(default_factory=list)
    tool_events: list[ToolEventRecord] = Field(default_factory=list)
    error_detail: str | None = None


class RunnerComparisonRow(BaseModel):
    """Aggregated benchmark metrics for a single runner execution."""

    model_config = ConfigDict(extra="forbid")

    run_id: UUID
    run_key: str
    golden_set_id: str
    runner_name: str
    client_version: str
    model_id: str
    requested_model_id: str | None = None
    billing_mode: BillingMode
    status: RunStatus
    config_hash: str
    started_at: datetime
    finished_at: datetime | None = None
    total_docs: int = Field(ge=0)
    verified_docs: int = Field(ge=0)
    refused_docs: int = Field(ge=0)
    timeout_docs: int = Field(ge=0)
    error_docs: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)
    verified_citation_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_iou: float = Field(ge=0.0, le=1.0)
    refusal_rate: float = Field(ge=0.0, le=1.0)
    mean_refusals_per_doc: float = Field(ge=0.0)
    avg_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    total_wall_time_s: float = Field(ge=0.0)
    total_input_tokens: int = Field(ge=0)
    total_output_tokens: int = Field(ge=0)
    total_cost_usd: Decimal = Field(default=Decimal("0"), max_digits=12, decimal_places=6)
    total_tool_calls: int = Field(ge=0)
    doc_scores: list[DocScore] = Field(default_factory=list)


class BenchmarkSummary(BaseModel):
    """Top-level JSON summary written to artifacts/benchmark_summary.json."""

    model_config = ConfigDict(extra="forbid")

    golden_set_id: str
    generated_at: datetime
    runners: list[RunnerComparisonRow]


@dataclass(slots=True)
class DriverExecutionResult:
    """Internal result returned by a benchmark driver after executing one document."""

    status: DocResultStatus
    client_version: str
    model_id: str
    billing_mode: BillingMode
    latency_ms: int
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: Decimal = field(default_factory=lambda: Decimal("0"))
    session: DocSessionSnapshot | None = None
    error_detail: str | None = None
