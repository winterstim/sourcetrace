from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from report.labels import (
    LINE_HIGHLIGHT_LABEL,
    LINE_HIGHLIGHT_NOTE,
    METADATA_SOURCE_LABEL,
    reason_label,
    source_label,
    value_caption,
)
from report.models import SiteBenchmarkRow, SiteCitation, SiteDocument, SiteValue
from report.site_data import SiteData

TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "templates"
STATIC_FILES = ("style.css", "proof-link.js")

SENTENCE = (
    "SourceTrace reads documents and locates each reported number at its exact spot on the "
    "source page."
)

API_REQUEST_EXAMPLE = """curl -X POST https://your-host.example/v1/extract \\
  -H "Authorization: Bearer $SOURCETRACE_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"document_url": "https://example.com/document.pdf", "doc_type": "<doc_type>"}'"""

WEBHOOK_EXAMPLE = """POST https://hooks.example.com/sourcetrace   (n8n or Zapier catch hook)
{
  "event": "document.verified",
  "doc_id": "<sha256 of the document>",
  "values": [
    {"field_path": "<field_path>", "value_raw": "<value>", "page_num": 1,
     "bbox_norm": [0.62, 0.81, 0.78, 0.84]}
  ]
}"""

INTEGRATION_NOTE = (
    "Illustrative integration shape. This is a sketch of how a hosted API and webhook could "
    "look. No hosted API or webhook is available yet."
)

BENCHMARK_HEADERS = (
    "Runner",
    "Client version",
    "Model",
    "Billing",
    "Documents",
    "Accuracy",
    "Verified citations",
    "Refusals",
    "Cost (USD)",
    "Avg latency (ms)",
)


@dataclass(slots=True, frozen=True)
class RectView:
    id: str
    x: str
    y: str
    width: str
    height: str
    css_class: str = ""


def _coord(value: float) -> str:
    return f"{value:.6f}"


def _rect_view(citation: SiteCitation) -> RectView:
    rect = citation.rect
    return RectView(
        id=citation.value_id,
        x=_coord(rect.x),
        y=_coord(rect.y),
        width=_coord(rect.width),
        height=_coord(rect.height),
        css_class="line" if citation.precision == "line" else "",
    )


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _benchmark_row(row: SiteBenchmarkRow) -> list[str]:
    return [
        row.runner_name,
        row.client_version or "-",
        row.model_id,
        row.billing_mode,
        str(row.docs_total),
        _percent(row.avg_accuracy),
        _percent(row.avg_verified_citation_rate),
        _percent(row.refusal_rate),
        f"{row.total_cost_usd:.4f}",
        f"{row.avg_latency_ms:.0f}",
    ]


def _environment() -> Environment:
    return Environment(
        loader=FileSystemLoader(TEMPLATES_DIR),
        autoescape=select_autoescape(["html", "j2"]),
        undefined=StrictUndefined,
        keep_trailing_newline=True,
    )


def _doc_title(document: SiteDocument) -> str:
    return document.title


def _hero(site: SiteData, titles: dict[str, str]) -> dict[str, object] | None:
    by_value: dict[str, SiteValue] = {value.value_id: value for value in site.values}
    pages = {(doc.doc_id, page.page_num): page for doc in site.documents for page in doc.pages}
    # Prefer a highlight that sits on the number itself for the front-page example.
    ordered = sorted(site.citations, key=lambda c: c.precision != "token")
    for citation in ordered:
        page = pages.get((citation.doc_id, citation.page_num))
        if page is None:
            continue
        value = by_value[citation.value_id]
        return {
            "image": page.image,
            "width": page.width,
            "height": page.height,
            "rect": _rect_view(citation),
            "caption": value_caption(
                titles[citation.doc_id],
                value.field_path,
                value.value_raw,
                value.currency,
                value.value_normalized,
            )
            + (f" ({LINE_HIGHLIGHT_LABEL})" if citation.precision == "line" else ""),
            "href": f"docs/{citation.doc_id}.html#{citation.value_id}",
        }
    return None


def render_site(site: SiteData, site_dir: Path) -> None:
    """Render index.html, one page per document, and copy the stylesheet and script."""
    assert site.metrics is not None
    metrics = site.metrics
    env = _environment()
    (site_dir / "docs").mkdir(parents=True, exist_ok=True)
    assets = site_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for name in STATIC_FILES:
        (assets / name).write_bytes((TEMPLATES_DIR / name).read_bytes())

    titles = {doc.doc_id: doc.title for doc in site.documents}
    headline = [{"value": str(metrics.verified_values), "label": "verified values"}]
    if metrics.verified_values > 0:
        headline.append(
            {
                "value": _percent(metrics.exact_highlight_rate),
                "label": "of document values with an exact highlight on the number",
            }
        )
    if metrics.line_highlights > 0:
        headline.append(
            {
                "value": str(metrics.line_highlights),
                "label": f"document values with a {LINE_HIGHLIGHT_LABEL} (the whole line)",
            }
        )
    if metrics.metadata_values > 0:
        headline.append(
            {
                "value": str(metrics.metadata_values),
                "label": "values taken from SEC EDGAR metadata instead of a page highlight",
            }
        )
    headline.append(
        {
            "value": f"{metrics.reconciliation_conserved} of {metrics.reconciliation_batches}",
            "label": "reconciliation batches with every row accounted for",
        }
    )
    index_context = {
        "prefix": "",
        "title": "SourceTrace",
        "sentence": SENTENCE,
        "headline": headline,
        "hero": _hero(site, titles),
        "documents": [
            {
                "href": f"docs/{doc.doc_id}.html",
                "title": _doc_title(doc),
                "value_count": len(doc.value_ids),
            }
            for doc in site.documents
        ],
        "benchmark_headers": BENCHMARK_HEADERS,
        "benchmark_rows": [_benchmark_row(row) for row in site.benchmark],
        "review_rows": [
            [source_label(row.source_service), reason_label(row.reason_code), str(row.item_count)]
            for row in metrics.review_queue
        ],
        "integration_note": INTEGRATION_NOTE,
        "api_request": API_REQUEST_EXAMPLE,
        "webhook": WEBHOOK_EXAMPLE,
    }
    (site_dir / "index.html").write_text(
        env.get_template("index.html.j2").render(index_context), encoding="utf-8"
    )

    values_by_doc: dict[str, list[SiteValue]] = {}
    for value in site.values:
        values_by_doc.setdefault(value.doc_id, []).append(value)
    citations_by_value = {citation.value_id: citation for citation in site.citations}
    for document in site.documents:
        pages = []
        for page in document.pages:
            rects = [
                _rect_view(citation)
                for citation in site.citations
                if citation.doc_id == document.doc_id and citation.page_num == page.page_num
            ]
            pages.append(
                {
                    "num": page.page_num,
                    "image": page.image,
                    "width": page.width,
                    "height": page.height,
                    "rects": rects,
                }
            )
        rows = [
            {
                "id": value.value_id,
                "field_path": value.field_path,
                "value": value.value_raw,
                "currency": value.currency or "",
                "page": (
                    METADATA_SOURCE_LABEL
                    if value.provenance == "metadata"
                    else ""
                    if value.page_num is None
                    else str(value.page_num)
                ),
                "precision_note": (
                    LINE_HIGHLIGHT_LABEL
                    if value.value_id in citations_by_value
                    and citations_by_value[value.value_id].precision == "line"
                    else ""
                ),
                "source_detail": value.provenance_detail or "",
                "linked": value.value_id in citations_by_value,
            }
            for value in values_by_doc.get(document.doc_id, [])
        ]
        doc_context = {
            "prefix": "../",
            "title": _doc_title(document),
            "doc_id": document.doc_id,
            "pages": pages,
            "rows": rows,
            "line_note": LINE_HIGHLIGHT_NOTE if any(r["precision_note"] for r in rows) else "",
        }
        (site_dir / "docs" / f"{document.doc_id}.html").write_text(
            env.get_template("document.html.j2").render(doc_context), encoding="utf-8"
        )
