from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue

from core_verify import GUARD_VERSION

BBox = tuple[float, float, float, float]

# How exactly a highlight sits on its value. "token": the box was measured on the page, so it
# covers the value. "line": the page layout was synthesised from text lines (HTML filings),
# so the box marks the line that holds the value, not the number itself.
BBoxPrecision = Literal["token", "line"]

PDF_MIME = "application/pdf"


@dataclass(slots=True, frozen=True)
class Fact:
    """One verified value with one citation, as exposed by report.v_verified_facts."""

    extraction_id: str
    doc_id: str
    doc_type: str
    field_path: str
    value_raw: str
    value_normalized: JsonValue
    currency: str | None
    citation_id: str | None
    page_num: int | None
    bbox_norm: tuple[float, ...] | None
    match_method: str | None
    match_score: float | None
    image_path: str | None
    verified_at: datetime
    provenance: str = "document"
    provenance_detail: str | None = None
    mime_type: str | None = None
    form_type: str | None = None
    citation_precision: str | None = None
    # Version of the checks the value last passed; None for a value stored before it was kept.
    guard_version: str | None = GUARD_VERSION

    @property
    def rechecked(self) -> bool:
        """True when the value passed the current guards. A value taken from registry metadata is
        never judged by the document guards, so it is not held to this."""
        return self.from_metadata or self.guard_version == GUARD_VERSION

    @property
    def bbox_precision(self) -> BBoxPrecision:
        """Token-precise when measured on a PDF page or on exact word geometry (HTML parsed
        with it, recorded on the citation); rows from older parses stay line-level."""
        if self.mime_type == PDF_MIME or self.citation_precision == "token":
            return "token"
        return "line"

    @property
    def from_metadata(self) -> bool:
        """True for a value taken from trusted registry metadata, which has no page to cite."""
        return self.provenance == "metadata"


@dataclass(slots=True, frozen=True)
class BenchRow:
    """Aggregated benchmark result for one runner execution."""

    run_id: str
    golden_set_id: str
    runner_name: str
    client_version: str
    model_id: str
    billing_mode: str
    status: str
    docs_total: int
    avg_accuracy: float | None
    avg_verified_citation_rate: float | None
    refusal_rate: float
    total_cost_usd: float
    avg_latency_ms: float


@dataclass(slots=True, frozen=True)
class ReconRow:
    """Conservation proof for one clean-reconcile batch plus registry freshness."""

    batch_id: str
    source_format: str
    source_rows: int
    loaded_rows: int
    quarantined_rows: int
    loaded_actual: int
    quarantined_actual: int
    conservation_verified: bool
    status: str
    registry_sync_status: str | None
    registry_synced_at: str | None


@dataclass(slots=True, frozen=True)
class ReviewRow:
    """Aggregate review queue count; never carries values or payloads."""

    source_service: str
    reason_code: str
    item_count: int


@dataclass(slots=True, frozen=True)
class ReviewConflict:
    """A published field that also sits in the pending review queue."""

    doc_id: str
    field_path: str


@dataclass(slots=True)
class ReportData:
    """Everything the exporters and gates read, loaded once per build."""

    facts: list[Fact] = field(default_factory=list)
    reviews: list[ReviewRow] = field(default_factory=list)
    bench: list[BenchRow] = field(default_factory=list)
    recon: list[ReconRow] = field(default_factory=list)
    conflicts: list[ReviewConflict] = field(default_factory=list)

    def source_watermark(self) -> str:
        """Latest verification timestamp across published values, or empty."""
        if not self.facts:
            return ""
        return max(fact.verified_at for fact in self.facts).isoformat()

    def restricted_to(self, doc_ids: frozenset[str]) -> "ReportData":
        """A copy limited to the given documents; counts-only review rows are unchanged."""
        return ReportData(
            facts=[f for f in self.facts if f.doc_id in doc_ids],
            reviews=self.reviews,
            bench=self.bench,
            recon=self.recon,
            conflicts=[c for c in self.conflicts if c.doc_id in doc_ids],
        )


class SitePage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_num: int
    image: str
    width: int
    height: int


class SiteDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str
    doc_type: str
    title: str
    pages: list[SitePage]
    value_ids: list[str]


class SiteValue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value_id: str
    doc_id: str
    field_path: str
    value_raw: str
    value_normalized: JsonValue
    currency: str | None
    page_num: int | None
    citation_id: str | None
    provenance: str = "document"
    provenance_detail: str | None = None
    # False when the value was last checked under older rules than the current ones.
    rechecked: bool = True


class SiteRect(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float
    y: float
    width: float
    height: float


class SiteCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    citation_id: str
    value_id: str
    doc_id: str
    page_num: int
    bbox_norm: list[float]
    rect: SiteRect
    match_method: str
    match_score: float | None
    precision: BBoxPrecision = "token"


class ReviewRowOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_service: str
    reason_code: str
    item_count: int


class ReconBatchOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_id: str
    status: str
    source_rows: int
    loaded_rows: int
    quarantined_rows: int


class SiteMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verified_values: int
    # Of the verified values: those that passed the current rules, and those that last passed
    # under older ones and have not been rechecked since.
    rechecked_values: int = 0
    not_rechecked_values: int = 0
    documents: int
    citations: int
    metadata_values: int = 0
    bbox_coverage: float
    exact_highlights: int = 0
    line_highlights: int = 0
    exact_highlight_rate: float = 1.0
    reconciliation_batches: int
    reconciliation_conserved: int
    reconciliation_pass_rate: float
    reconciliation_source_rows: int
    reconciliation_unchecked: list[ReconBatchOut]
    review_backlog: int
    review_queue: list[ReviewRowOut]
    source_watermark: str


class SiteBenchmarkRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    runner_name: str
    client_version: str
    model_id: str
    billing_mode: str
    docs_total: int
    avg_accuracy: float | None
    avg_verified_citation_rate: float | None
    refusal_rate: float
    total_cost_usd: float
    avg_latency_ms: float
