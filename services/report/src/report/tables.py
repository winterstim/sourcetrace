from dataclasses import dataclass
from decimal import Decimal
from urllib.parse import quote

from openpyxl.utils import get_column_letter  # type: ignore[import-untyped]

from report.facts import is_cited
from report.labels import human_value, humanize, reason_label, source_label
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
    "field_label",
    "value_display",
    "value_reported",
    "value_number",
    "table_scale",
    "rechecked",
)


def _number(amount: Decimal | None) -> int | float | None:
    if amount is None:
        return None
    return int(amount) if amount == amount.to_integral_value() else float(amount)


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
        human = human_value(fact.value_raw, fact.currency, fact.value_normalized)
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
                humanize(fact.field_path),
                human.display,
                human.reported,
                _number(human.amount),
                human.scale,
                "n/a" if fact.from_metadata else "yes" if fact.rechecked else "no",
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
                "PASS" if row.source_rows == row.loaded_rows + row.quarantined_rows else "FAIL",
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
            "conservation_result",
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
    source_i = FACTS_HEADERS.index("source")
    page_i = FACTS_HEADERS.index("page_num")
    highlight_i = FACTS_HEADERS.index("highlight")
    document_rows = [row for row in facts_rows if row[source_i] == "document"]
    n_values = sum(1 for row in facts_rows if row[FACTS_HEADERS.index("value_count")] == 1)
    n_document = len(document_rows)
    value_i = FACTS_HEADERS.index("value_count")
    rechecked_i = FACTS_HEADERS.index("rechecked")
    n_not_rechecked = sum(1 for row in facts_rows if row[value_i] == 1 and row[rechecked_i] == "no")
    n_current = sum(1 for row in facts_rows if row[value_i] == 1 and row[rechecked_i] == "yes")
    n_metadata = sum(1 for row in facts_rows if row[value_i] == 1 and row[rechecked_i] == "n/a")
    pages = [row[page_i] for row in document_rows]
    n_paged = sum(1 for page in pages if isinstance(page, int) and page >= 1)
    n_exact = sum(1 for row in document_rows if row[highlight_i] == "exact")
    n_line = sum(1 for row in document_rows if row[highlight_i] == "line")
    has_bench = bool(data.bench)
    accuracies = [row.avg_accuracy for row in data.bench if row.avg_accuracy is not None]
    n_passed = sum(1 for row in recon_rows if row[-1] == "PASS")
    bench_rows: list[tuple[str, Cell, Formula]] = [
        (
            "Benchmark runs",
            len(data.bench),
            Formula("=MAX(COUNTA(Benchmark_Results!A:A)-1,0)"),
        ),
        (
            "Average benchmark accuracy",
            round(sum(accuracies) / len(accuracies), 6) if accuracies else "n/a",
            Formula('=IFERROR(AVERAGE(Benchmark_Results!F:F),"n/a")'),
        ),
    ]
    # Column B holds the computed value so viewers that do not recalculate (pandas, Quick Look,
    # GitHub preview) still show numbers; column C keeps the live formula for Excel and Sheets.
    summary_rows: list[tuple[str, Cell, Formula]] = [
        ("Verified values", n_values, Formula(f"=SUM({facts_col['value_count']})")),
        (
            "Values read from a document",
            n_document,
            Formula(f"=COUNTIFS({from_document})"),
        ),
        (
            "Values with a source page",
            n_paged,
            Formula(f'=COUNTIFS({from_document},{facts_col["page_num"]},">=1")'),
        ),
        (
            "Values with an exact highlight",
            n_exact,
            Formula(f'=COUNTIFS({from_document},{facts_col["highlight"]},"exact")'),
        ),
        (
            "Values with a line-level highlight",
            n_line,
            Formula(f'=COUNTIFS({from_document},{facts_col["highlight"]},"line")'),
        ),
        (
            "Source coverage",
            round(n_paged / n_document, 6) if n_document else 0,
            Formula("=IFERROR(C4/C3,0)"),
        ),
        (
            "Exact highlight rate",
            round(n_exact / n_document, 6) if n_document else 0,
            Formula("=IFERROR(C5/C3,0)"),
        ),
        (
            "Reconciliation batches",
            len(data.recon),
            Formula("=MAX(COUNTA(Reconciliation_Audit!A:A)-1,0)"),
        ),
        (
            "Batches with every row accounted for",
            n_passed,
            Formula('=COUNTIF(Reconciliation_Audit!H:H,"PASS")'),
        ),
        (
            "Review queue backlog",
            sum(row.item_count for row in data.reviews),
            Formula("=SUM(Review_Queue!C:C)"),
        ),
        (
            "Values verified under the current rules",
            n_current,
            Formula(f'=COUNTIFS({facts_col["value_count"]},1,{facts_col["rechecked"]},"yes")'),
        ),
        (
            "Values not rechecked under the current rules",
            n_not_rechecked,
            Formula(f'=COUNTIFS({facts_col["value_count"]},1,{facts_col["rechecked"]},"no")'),
        ),
        (
            "Values from SEC EDGAR metadata (not judged by the document rules)",
            n_metadata,
            Formula(f'=COUNTIFS({facts_col["value_count"]},1,{facts_col["rechecked"]},"n/a")'),
        ),
    ]
    if has_bench:
        position = next(
            i for i, row in enumerate(summary_rows) if row[0] == "Reconciliation batches"
        )
        summary_rows[position:position] = bench_rows
    summary = Sheet(
        "Executive_Summary",
        ("metric", "value", "live_formula"),
        [[metric, value, formula] for metric, value, formula in summary_rows],
    )
    # A benchmark tab with no runs would be an empty sheet, so it is left out.
    return [summary, facts, *([bench] if has_bench else []), recon, review]
