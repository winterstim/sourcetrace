from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal
from uuid import UUID

import duckdb
from pydantic import BaseModel, ConfigDict, Field

from sourcetrace_platform.runs import RunStatus

ReasonCode = Literal[
    "PARSE_ERROR",
    "MISSING_REQUIRED_FIELD",
    "INVALID_DATE",
    "INVALID_CURRENCY",
    "INVALID_AMOUNT",
    "SCHEMA_TYPE_ERROR",
    "NO_REGISTRY_MATCH",
    "AMBIGUOUS_MATCH_UNRESOLVED",
]

SourceFormat = Literal["csv", "json"]
MatchMethod = Literal["exact", "rapidfuzz", "llm"]


class CandidateEntity(BaseModel):
    """Minimal registry candidate sent to the LLM tie-breaker."""

    model_config = ConfigDict(extra="forbid")

    company_id: int
    legal_name: str
    jurisdiction: str


class MatchDecision(BaseModel):
    """Structured tie-breaker decision returned by llm-adapter."""

    model_config = ConfigDict(extra="forbid")

    selected_company_id: int | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=1)


class MatchBreakdown(BaseModel):
    """Counts of loaded records grouped by reconciliation method."""

    model_config = ConfigDict(extra="forbid")

    exact: int = Field(default=0, ge=0)
    rapidfuzz: int = Field(default=0, ge=0)
    llm: int = Field(default=0, ge=0)


class BatchProof(BaseModel):
    """Conservation and reconciliation proof persisted in reconciliation_reports."""

    model_config = ConfigDict(extra="forbid")

    batch_id: UUID
    source_sha256: str
    source_rows: int = Field(ge=0)
    loaded_rows: int = Field(ge=0)
    quarantined_rows: int = Field(ge=0)
    delta: int
    verified: bool
    match_breakdown: MatchBreakdown
    quarantine_by_reason: dict[str, int]
    llm_calls: int = Field(ge=0)
    llm_cost_usd: Decimal = Field(ge=Decimal("0"))


class CleanReconcileResult(BaseModel):
    """Summary returned by a clean-reconcile batch run."""

    model_config = ConfigDict(extra="forbid")

    batch_id: UUID
    run_id: UUID
    status: RunStatus
    source_uri: str
    source_format: SourceFormat
    source_sha256: str
    source_rows: int = Field(ge=0)
    loaded_rows: int = Field(ge=0)
    quarantined_rows: int = Field(ge=0)
    conservation_verified: bool
    quarantine_rate: float = Field(ge=0.0, le=1.0)
    match_breakdown: MatchBreakdown
    quarantine_by_reason: dict[str, int]
    llm_calls: int = Field(ge=0)
    llm_cost_usd: Decimal = Field(ge=Decimal("0"))
    duration_ms: int = Field(ge=0)
    proof: BatchProof


@dataclass(slots=True)
class StagedRow:
    source_row_num: int
    raw_line: str
    parsed_ok: bool
    parse_error: str | None
    payload_json: str | None


@dataclass(slots=True)
class StagingOutcome:
    conn: duckdb.DuckDBPyConnection
    source_sha256: str
    source_format: SourceFormat
    source_rows: int
    detected_encoding: str


@dataclass(slots=True)
class ValidatedRow:
    source_row_num: int
    raw_company_name: str
    amount_minor_units: int
    currency: str
    txn_date: date
    source_pointer: str
    raw_payload: dict[str, object]


@dataclass(slots=True)
class QuarantinedRow:
    source_row_num: int
    reason_code: ReasonCode
    reason_detail: str
    raw_payload: dict[str, object]


@dataclass(slots=True)
class ValidationOutcome:
    validated: list[ValidatedRow]
    quarantined: list[QuarantinedRow]
    source_rows: int


@dataclass(slots=True)
class RegistryEntry:
    company_id: int
    legal_name: str
    normalized_name: str
    jurisdiction: str


@dataclass(slots=True)
class LoadedRecord:
    record_id: UUID
    batch_id: UUID
    source_row_num: int
    raw_company_name: str
    matched_company_id: int
    match_method: MatchMethod
    match_score: Decimal
    amount_minor_units: int
    currency: str
    txn_date: date
    source_pointer: str


@dataclass(slots=True)
class MatchOutcome:
    loaded: list[LoadedRecord]
    quarantined: list[QuarantinedRow]
    match_breakdown: MatchBreakdown
    llm_calls: int
    llm_cost_usd: Decimal
