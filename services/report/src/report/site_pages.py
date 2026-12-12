import hashlib
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from report.images import bbox_to_rect, crop_around, pad_box
from report.labels import (
    LINE_HIGHLIGHT_LABEL,
    LINE_HIGHLIGHT_NOTE,
    METADATA_SOURCE_LABEL,
    display_company,
    human_value,
    humanize,
    reason_label,
    source_label,
    value_caption,
)
from report.models import SiteBenchmarkRow, SiteCitation, SiteDocument, SitePage, SiteValue
from report.site_data import SiteData

TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "templates"
STATIC_FILES = ("style.css", "proof-link.js")

SENTENCE = (
    "SourceTrace links each value read from a document to where it sits on the source page: "
    "an exact highlight where the number was measured, a line-level highlight where only its "
    "line is known. Values taken from SEC EDGAR metadata are labelled as such."
)

NOT_RECHECKED_LABEL = "not rechecked under current rules"
STALE_NOTE = (
    "Values marked '" + NOT_RECHECKED_LABEL + "' were verified under earlier checks and have not "
    "been run through the current ones yet."
)

COMPANY_FIELDS = ("company_name", "vendor_name")
DATE_FIELDS = ("filing_date", "issue_date", "period_end")
MAX_ALT_FIELDS = 6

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
    "A sketch of how a hosted API and webhook could look. No hosted API or webhook is "
    "available yet."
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


def _rect_view(citation: SiteCitation, page: SitePage | None = None) -> RectView:
    rect = citation.rect
    x, y, width, height = rect.x, rect.y, rect.width, rect.height
    if page is not None:
        padded = pad_box(
            (rect.x, rect.y, rect.x + rect.width, rect.y + rect.height), page.width, page.height
        )
        x, y, width, height = bbox_to_rect(padded)
    return RectView(
        id=citation.value_id,
        x=_coord(x),
        y=_coord(y),
        width=_coord(width),
        height=_coord(height),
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


def _stylesheet_version() -> str:
    """Short content hash so browsers refetch the stylesheet when it changes."""
    return hashlib.sha256((TEMPLATES_DIR / "style.css").read_bytes()).hexdigest()[:10]


def _environment() -> Environment:
    env = Environment(
        loader=FileSystemLoader(TEMPLATES_DIR),
        autoescape=select_autoescape(["html", "j2"]),
        undefined=StrictUndefined,
        keep_trailing_newline=True,
    )
    env.globals["css_version"] = _stylesheet_version()
    return env


def _doc_title(document: SiteDocument) -> str:
    return document.title


def _title_parts(title: str) -> dict[str, str]:
    """Split "Company - Form, dated X" into display parts; presentation only."""
    company, sep, rest = title.partition(" - ")
    if not sep:
        return {"company": title, "form": "", "when": ""}
    form, _, when = rest.partition(", ")
    return {"company": company, "form": form, "when": when}


def _value_key(doc_id: str, value_id: str) -> tuple[str, str]:
    """Anchor ids repeat across documents, so a value is only identified with its document."""
    return doc_id, value_id


def _page_alt(title: str, page_num: int, labels: list[str]) -> str:
    alt = f"Page {page_num} of {title}"
    if not labels:
        return alt
    shown = labels[:MAX_ALT_FIELDS]
    extra = len(labels) - len(shown)
    tail = f" and {extra} more" if extra > 0 else ""
    return f"{alt}, highlighted: {', '.join(shown)}{tail}"


def _sort_key_documents(site: SiteData) -> list[SiteDocument]:
    """Company name A to Z, newest filing first within a company."""
    first: dict[tuple[str, tuple[str, ...]], str] = {}
    for value in site.values:
        for group, fields in (("company", COMPANY_FIELDS), ("date", DATE_FIELDS)):
            if value.field_path in fields and value.value_raw.strip():
                first.setdefault((value.doc_id, (group, value.field_path)), value.value_raw.strip())

    def pick(doc_id: str, group: str, fields: tuple[str, ...]) -> str:
        for name in fields:
            found = first.get((doc_id, (group, name)))
            if found:
                return found
        return ""

    ordered = sorted(
        site.documents,
        key=lambda d: pick(d.doc_id, "date", DATE_FIELDS),
        reverse=True,
    )
    return sorted(
        ordered,
        key=lambda d: (
            not pick(d.doc_id, "company", COMPANY_FIELDS),
            display_company(pick(d.doc_id, "company", COMPANY_FIELDS)).casefold(),
        ),
    )


def _as_of(watermark: str) -> str:
    """The calendar day of the newest verified value, or empty when there is none."""
    return watermark[:10] if len(watermark) >= 10 else ""


def _hero(site: SiteData, titles: dict[str, str], site_dir: Path) -> dict[str, object] | None:
    by_value: dict[tuple[str, str], SiteValue] = {
        _value_key(value.doc_id, value.value_id): value for value in site.values
    }
    pages = {(doc.doc_id, page.page_num): page for doc in site.documents for page in doc.pages}
    # Prefer a highlight that sits on the number itself for the front-page example.
    ordered = sorted(site.citations, key=lambda c: c.precision != "token")
    for citation in ordered:
        page = pages.get((citation.doc_id, citation.page_num))
        if page is None:
            continue
        value = by_value[_value_key(citation.doc_id, citation.value_id)]
        # A zoomed band around the value: a full page shrunk to a phone screen is unreadable.
        crop_name = f"{Path(page.image).stem}_hero.webp"
        crop_rel = f"{Path(page.image).parent.as_posix()}/{crop_name}"
        padded = pad_box(
            (
                citation.rect.x,
                citation.rect.y,
                citation.rect.x + citation.rect.width,
                citation.rect.y + citation.rect.height,
            ),
            page.width,
            page.height,
        )
        # The crop is cut from the full-size raster when it is still there: the published page
        # image is shrunk to fit the page, and a crop of it would be soft.
        raster = site.page_sources.get((citation.doc_id, citation.page_num))
        source = raster if raster is not None and raster.is_file() else site_dir / page.image
        crop_w, crop_h, (rx, ry, rw, rh) = crop_around(source, site_dir / crop_rel, padded)
        return {
            "image": crop_rel,
            "alt": _page_alt(
                titles[citation.doc_id], citation.page_num, [humanize(value.field_path)]
            ),
            "width": crop_w,
            "height": crop_h,
            "rect": RectView(
                id=citation.value_id,
                x=_coord(rx),
                y=_coord(ry),
                width=_coord(rw),
                height=_coord(rh),
            ),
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
    headline = [
        {
            "value": str(metrics.rechecked_values),
            "label": "values verified under the current rules",
        }
    ]
    if metrics.not_rechecked_values > 0:
        headline.append(
            {
                "value": str(metrics.not_rechecked_values),
                "label": (
                    "values verified under earlier rules, not rechecked yet "
                    f"(marked '{NOT_RECHECKED_LABEL}' on their pages)"
                ),
            }
        )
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
                "label": (
                    "values taken from SEC EDGAR metadata, labelled as such (no page highlight)"
                ),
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
        "hero": _hero(site, titles, site_dir),
        "as_of": _as_of(metrics.source_watermark),
        "documents": [
            {
                "href": f"docs/{doc.doc_id}.html",
                "title": _doc_title(doc),
                **_title_parts(_doc_title(doc)),
                "value_count": len(doc.value_ids),
            }
            for doc in _sort_key_documents(site)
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
    citations_by_value = {
        _value_key(citation.doc_id, citation.value_id): citation for citation in site.citations
    }
    values_by_key = {_value_key(value.doc_id, value.value_id): value for value in site.values}
    for document in site.documents:
        pages = []
        for page in document.pages:
            on_page = [
                citation
                for citation in site.citations
                if citation.doc_id == document.doc_id and citation.page_num == page.page_num
            ]
            rects = [_rect_view(citation, page) for citation in on_page]
            labels = [
                humanize(values_by_key[_value_key(c.doc_id, c.value_id)].field_path)
                for c in on_page
            ]
            pages.append(
                {
                    "num": page.page_num,
                    "alt": _page_alt(_doc_title(document), page.page_num, labels),
                    "image": page.image,
                    "width": page.width,
                    "height": page.height,
                    "rects": rects,
                }
            )
        rows = []
        for value in values_by_doc.get(document.doc_id, []):
            key = _value_key(value.doc_id, value.value_id)
            human = human_value(value.value_raw, value.currency, value.value_normalized)
            shown = (
                display_company(human.display)
                if value.field_path in COMPANY_FIELDS
                else human.display
            )
            rows.append(
                {
                    "id": value.value_id,
                    "label": humanize(value.field_path),
                    "field_path": value.field_path,
                    "value": shown,
                    "reported": human.reported,
                    "raw": value.value_raw,
                    "page": (
                        METADATA_SOURCE_LABEL
                        if value.provenance == "metadata"
                        else ""
                        if value.page_num is None
                        else str(value.page_num)
                    ),
                    "precision_note": (
                        LINE_HIGHLIGHT_LABEL
                        if key in citations_by_value and citations_by_value[key].precision == "line"
                        else ""
                    ),
                    "is_metadata": value.provenance == "metadata",
                    "source_detail": value.provenance_detail or "",
                    "stale": not value.rechecked,
                    "linked": key in citations_by_value,
                    "anchor": key not in citations_by_value,
                }
            )
        doc_context = {
            "prefix": "../",
            "title": _doc_title(document),
            "doc_id": document.doc_id,
            "pages": pages,
            "rows": rows,
            "line_note": LINE_HIGHLIGHT_NOTE if any(r["precision_note"] for r in rows) else "",
            "stale_note": STALE_NOTE if any(r["stale"] for r in rows) else "",
            "stale_label": NOT_RECHECKED_LABEL,
        }
        (site_dir / "docs" / f"{document.doc_id}.html").write_text(
            env.get_template("document.html.j2").render(doc_context), encoding="utf-8"
        )
