from dataclasses import dataclass
from urllib.parse import quote

from openpyxl.utils import get_column_letter  # type: ignore[import-untyped]

from report.facts import is_cited
from report.labels import reason_label, source_label
from report.models import Fact, ReportData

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
    page = "" if page_num is None else f"&page={page_num}"
    return f"{base_url}#doc={doc_id}{page}&field={quote(field_path, safe='')}"


FACTS_HEADERS = (
    "doc_id",
    "doc_type",
    "field_path",
    "value_raw",
    "currency",
    "page_num",
    "bbox_norm",
    "proof_url",
    "value_count",
    "source",
    "highlight",
)


def _column(sheet: str, header: str, headers: tuple[str, ...]) -> str:
    """Whole-column reference such as ``Verified_Facts!I:I``; grows with the data."""
    letter = get_column_letter(headers.index(header) + 1)
    return f"{sheet}!{letter}:{letter}"


def _highlight_label(fact: Fact) -> str:
    """`exact` when the box sits on the value, `line` when it covers its whole line."""
    if fact.from_metadata or not is_cited(fact):
        return ""
    return "exact" if fact.bbox_precision == "token" else "line"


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
                _highlight_label(fact),
            ]
        )
    facts = Sheet("Verified_Facts", FACTS_HEADERS, facts_rows)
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
        ("source", "reason", "item_count"),
        [
            [source_label(row.source_service), reason_label(row.reason_code), row.item_count]
            for row in data.reviews
        ],
    )
    facts_col = {name: _column("Verified_Facts", name, FACTS_HEADERS) for name in FACTS_HEADERS}
    # One definition for the site and the workbook: the share is over values read from a
    # document. Values taken from SEC EDGAR metadata have no page and are counted apart.
    from_document = f'{facts_col["source"]},"document"'
    summary = Sheet(
        "Executive_Summary",
        ("metric", "value"),
        [
            ["Verified values", Formula(f"=SUM({facts_col['value_count']})")],
            ["Values read from a document", Formula(f"=COUNTIFS({from_document})")],
            [
                "Values with a source page",
                Formula(f'=COUNTIFS({from_document},{facts_col["page_num"]},">=1")'),
            ],
            [
                "Values with an exact highlight",
                Formula(f'=COUNTIFS({from_document},{facts_col["highlight"]},"exact")'),
            ],
            [
                "Values with a line-level highlight",
                Formula(f'=COUNTIFS({from_document},{facts_col["highlight"]},"line")'),
            ],
            ["Source coverage", Formula("=IFERROR(B4/B3,0)")],
            ["Exact highlight rate", Formula("=IFERROR(B5/B3,0)")],
            ["Benchmark runs", Formula("=MAX(COUNTA(Benchmark_Results!A:A)-1,0)")],
            [
                "Average benchmark accuracy",
                Formula("=IFERROR(AVERAGE(Benchmark_Results!F:F),0)"),
            ],
            [
                "Reconciliation batches",
                Formula("=MAX(COUNTA(Reconciliation_Audit!A:A)-1,0)"),
            ],
            [
                "Batches with every row accounted for",
                Formula('=COUNTIF(Reconciliation_Audit!H:H,"PASS")'),
            ],
            ["Review queue backlog", Formula("=SUM(Review_Queue!C:C)")],
        ],
    )
    return [summary, facts, bench, recon, review]
