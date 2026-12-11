from dataclasses import dataclass
from urllib.parse import quote

from report.models import ReportData

SHEET_NAMES = (
    "Executive_Summary",
    "Verified_Facts",
    "Benchmark_Results",
    "Reconciliation_Audit",
    "Review_Queue",
)


@dataclass(slots=True, frozen=True)
class Formula:
    """A spreadsheet formula; plain strings are always written as text."""

    text: str


Cell = str | int | float | bool | Formula | None


@dataclass(slots=True, frozen=True)
class Sheet:
    """One tab: a header row and data rows shared by the Excel and Google Sheets exporters."""

    name: str
    headers: tuple[str, ...]
    rows: list[list[Cell]]


def proof_url(base_url: str, doc_id: str, page_num: int | None, field_path: str) -> str:
    """Link that opens the highlighted source region on the published site."""
    page = "" if page_num is None else str(page_num)
    return f"{base_url}#doc={doc_id}&page={page}&field={quote(field_path, safe='')}"


def _last_row(rows: list[list[Cell]]) -> int:
    return max(len(rows) + 1, 2)


def build_sheets(data: ReportData, site_base_url: str) -> list[Sheet]:
    """Build the five tabs in publish order; the summary tab holds formulas over the others."""
    seen_extractions: set[str] = set()
    facts_rows: list[list[Cell]] = []
    for fact in data.facts:
        first = fact.extraction_id not in seen_extractions
        seen_extractions.add(fact.extraction_id)
        facts_rows.append(
            [
                fact.doc_id,
                fact.doc_type,
                fact.field_path,
                fact.value_raw,
                fact.currency,
                fact.page_num,
                None if fact.bbox_norm is None else str(list(fact.bbox_norm)),
                proof_url(site_base_url, fact.doc_id, fact.page_num, fact.field_path),
                1 if first else 0,
                "SEC EDGAR metadata" if fact.from_metadata else "document",
            ]
        )
    facts = Sheet(
        "Verified_Facts",
        (
            "doc_id",
            "doc_type",
            "field_path",
            "value_raw",
            "currency",
            "page_num",
            "bbox_norm",
            "proof_url",
            "extraction_row",
            "source",
        ),
        facts_rows,
    )
    bench = Sheet(
        "Benchmark_Results",
        (
            "runner_name",
            "client_version",
            "model_id",
            "billing_mode",
            "docs_total",
            "avg_accuracy",
            "avg_verified_citation_rate",
            "refusal_rate",
            "total_cost_usd",
            "avg_latency_ms",
        ),
        [
            [
                row.runner_name,
                row.client_version,
                row.model_id,
                row.billing_mode,
                row.docs_total,
                row.avg_accuracy,
                row.avg_verified_citation_rate,
                row.refusal_rate,
                row.total_cost_usd,
                row.avg_latency_ms,
            ]
            for row in data.bench
        ],
    )
    recon_rows: list[list[Cell]] = []
    for offset, row in enumerate(data.recon):
        line = offset + 2
        recon_rows.append(
            [
                row.batch_id,
                row.source_format,
                row.source_rows,
                row.loaded_rows,
                row.quarantined_rows,
                row.conservation_verified,
                row.status,
                Formula(f'=IF(C{line}=D{line}+E{line},"PASS","FAIL")'),
                row.registry_sync_status,
                row.registry_synced_at,
            ]
        )
    recon = Sheet(
        "Reconciliation_Audit",
        (
            "batch_id",
            "source_format",
            "source_rows",
            "loaded_rows",
            "quarantined_rows",
            "conservation_verified",
            "status",
            "conservation_proof",
            "registry_sync_status",
            "registry_synced_at",
        ),
        recon_rows,
    )
    review = Sheet(
        "Review_Queue",
        ("source_service", "reason_code", "item_count"),
        [[row.source_service, row.reason_code, row.item_count] for row in data.reviews],
    )
    f_last = _last_row(facts.rows)
    b_last = _last_row(bench.rows)
    r_last = _last_row(recon.rows)
    q_last = _last_row(review.rows)
    summary = Sheet(
        "Executive_Summary",
        ("metric", "value"),
        [
            ["Verified values", Formula(f"=SUM(Verified_Facts!I2:I{f_last})")],
            [
                "Citations with a source page",
                Formula(f'=COUNTIF(Verified_Facts!F2:F{f_last},">=1")'),
            ],
            [
                "Source coverage",
                Formula(f"=IFERROR(B3/COUNTA(Verified_Facts!A2:A{f_last}),0)"),
            ],
            ["Benchmark runs", Formula(f"=COUNTA(Benchmark_Results!A2:A{b_last})")],
            [
                "Average benchmark accuracy",
                Formula(f"=IFERROR(AVERAGE(Benchmark_Results!F2:F{b_last}),0)"),
            ],
            ["Reconciliation batches", Formula(f"=COUNTA(Reconciliation_Audit!A2:A{r_last})")],
            [
                "Batches with every row accounted for",
                Formula(f'=COUNTIF(Reconciliation_Audit!H2:H{r_last},"PASS")'),
            ],
            ["Review queue backlog", Formula(f"=SUM(Review_Queue!C2:C{q_last})")],
        ],
    )
    return [summary, facts, bench, recon, review]
