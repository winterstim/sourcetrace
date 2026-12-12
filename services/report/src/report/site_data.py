import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from report.config import ReportSettings
from report.facts import anchor_ids, is_cited
from report.images import bbox_to_rect, convert_page_to_webp, page_asset_name, validate_bbox
from report.labels import document_title
from report.models import (
    Fact,
    ReconBatchOut,
    ReportData,
    ReviewRowOut,
    SiteBenchmarkRow,
    SiteCitation,
    SiteDocument,
    SiteMetrics,
    SitePage,
    SiteRect,
    SiteValue,
)
from sourcetrace_platform.paths import page_image_name

PAGES_SUBDIR = "assets/pages"


@dataclass(slots=True)
class SiteData:
    """The JSON contract written to dist/site/data plus page bookkeeping."""

    documents: list[SiteDocument] = field(default_factory=list)
    values: list[SiteValue] = field(default_factory=list)
    citations: list[SiteCitation] = field(default_factory=list)
    metrics: SiteMetrics | None = None
    benchmark: list[SiteBenchmarkRow] = field(default_factory=list)
    missing_pages: list[tuple[str, int]] = field(default_factory=list)
    # The full-size page rasters the published WebPs were made from, for sharper crops.
    page_sources: dict[tuple[str, int], Path] = field(default_factory=dict)


def compute_metrics(data: ReportData) -> SiteMetrics:
    """Headline numbers shared by the site, the build metrics and the gates."""
    cited = sum(1 for fact in data.facts if is_cited(fact))
    exact = sum(1 for fact in data.facts if is_cited(fact) and fact.bbox_precision == "token")
    total = sum(1 for fact in data.facts if not fact.from_metadata)
    checked = [row for row in data.recon if row.status == "completed"]
    conserved = sum(
        1
        for row in checked
        if row.conservation_verified and row.source_rows == row.loaded_rows + row.quarantined_rows
    )
    extractions = {fact.extraction_id for fact in data.facts}
    # Values from registry metadata are not judged by the document rules, so they are counted
    # apart and never as "verified under the current rules".
    documents = {fact.extraction_id for fact in data.facts if not fact.from_metadata}
    current = {fact.extraction_id for fact in data.facts if fact.rechecked} & documents
    return SiteMetrics(
        verified_values=len(extractions),
        rechecked_values=len(current),
        not_rechecked_values=len(documents - current),
        documents=len({fact.doc_id for fact in data.facts}),
        citations=cited,
        metadata_values=sum(1 for fact in data.facts if fact.from_metadata),
        bbox_coverage=1.0 if total == 0 else round(cited / total, 6),
        exact_highlights=exact,
        line_highlights=cited - exact,
        exact_highlight_rate=1.0 if total == 0 else round(exact / total, 6),
        reconciliation_batches=len(checked),
        reconciliation_conserved=conserved,
        reconciliation_pass_rate=1.0 if not checked else round(conserved / len(checked), 6),
        reconciliation_source_rows=sum(row.source_rows for row in checked),
        reconciliation_unchecked=[
            ReconBatchOut(
                batch_id=row.batch_id,
                status=row.status,
                source_rows=row.source_rows,
                loaded_rows=row.loaded_rows,
                quarantined_rows=row.quarantined_rows,
            )
            for row in data.recon
            if row.status != "completed"
        ],
        review_backlog=sum(row.item_count for row in data.reviews),
        review_queue=[
            ReviewRowOut(
                source_service=row.source_service,
                reason_code=row.reason_code,
                item_count=row.item_count,
            )
            for row in data.reviews
        ],
        source_watermark=data.source_watermark(),
    )


def resolve_page_png(settings: ReportSettings, fact: Fact) -> Path | None:
    """Find the rendered PNG for a cited page, or None when it is missing."""
    if fact.page_num is None:
        return None
    candidates: list[Path] = []
    if fact.image_path:
        recorded = Path(fact.image_path)
        candidates.append(recorded if recorded.is_absolute() else settings.data_dir / recorded)
    candidates.append(settings.pages_source_dir() / page_image_name(fact.doc_id, fact.page_num))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _write_json(path: Path, payload: BaseModel | Sequence[BaseModel]) -> None:
    if isinstance(payload, BaseModel):
        body: object = payload.model_dump(mode="json")
    else:
        body = [item.model_dump(mode="json") for item in payload]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def build_site_data(data: ReportData, settings: ReportSettings, site_dir: Path) -> SiteData:
    """Convert page images and write documents, values, citations, metrics and benchmark JSON."""
    result = SiteData()
    ids = anchor_ids(data.facts)
    pages: dict[tuple[str, int], SitePage] = {}
    doc_types: dict[str, str] = {}
    doc_facts: dict[str, list[Fact]] = {}
    doc_forms: dict[str, str] = {}
    doc_value_ids: dict[str, list[str]] = {}

    for fact, value_id in zip(data.facts, ids, strict=True):
        doc_types[fact.doc_id] = fact.doc_type
        if fact.form_type:
            doc_forms[fact.doc_id] = fact.form_type
        doc_facts.setdefault(fact.doc_id, []).append(fact)
        doc_value_ids.setdefault(fact.doc_id, []).append(value_id)
        result.values.append(
            SiteValue(
                value_id=value_id,
                doc_id=fact.doc_id,
                field_path=fact.field_path,
                value_raw=fact.value_raw,
                value_normalized=fact.value_normalized,
                currency=fact.currency,
                page_num=fact.page_num,
                citation_id=fact.citation_id,
                provenance=fact.provenance,
                provenance_detail=fact.provenance_detail,
                rechecked=fact.rechecked,
            )
        )
        if not is_cited(fact):
            continue
        assert fact.page_num is not None and fact.citation_id is not None
        assert fact.match_method is not None
        bbox = validate_bbox(fact.bbox_norm)
        x, y, width, height = bbox_to_rect(bbox)
        result.citations.append(
            SiteCitation(
                citation_id=fact.citation_id,
                value_id=value_id,
                doc_id=fact.doc_id,
                page_num=fact.page_num,
                bbox_norm=list(bbox),
                rect=SiteRect(x=x, y=y, width=width, height=height),
                match_method=fact.match_method,
                match_score=fact.match_score,
                precision=fact.bbox_precision,
            )
        )
        key = (fact.doc_id, fact.page_num)
        if key in pages or key in result.missing_pages:
            continue
        source = resolve_page_png(settings, fact)
        if source is None:
            result.missing_pages.append(key)
            continue
        result.page_sources[key] = source
        name = page_asset_name(fact.doc_id, fact.page_num)
        page_w, page_h = convert_page_to_webp(source, site_dir / PAGES_SUBDIR / name)
        pages[key] = SitePage(
            page_num=fact.page_num, image=f"{PAGES_SUBDIR}/{name}", width=page_w, height=page_h
        )

    for doc_id in sorted(doc_types):
        result.documents.append(
            SiteDocument(
                doc_id=doc_id,
                doc_type=doc_types[doc_id],
                title=document_title(
                    doc_types[doc_id], doc_id, doc_facts[doc_id], form_type=doc_forms.get(doc_id)
                ),
                pages=[pages[key] for key in sorted(pages) if key[0] == doc_id],
                value_ids=doc_value_ids[doc_id],
            )
        )
    result.metrics = compute_metrics(data)
    result.benchmark = [
        SiteBenchmarkRow(
            runner_name=row.runner_name,
            client_version=row.client_version,
            model_id=row.model_id,
            billing_mode=row.billing_mode,
            docs_total=row.docs_total,
            avg_accuracy=row.avg_accuracy,
            avg_verified_citation_rate=row.avg_verified_citation_rate,
            refusal_rate=row.refusal_rate,
            total_cost_usd=row.total_cost_usd,
            avg_latency_ms=row.avg_latency_ms,
        )
        for row in data.bench
    ]

    data_dir = site_dir / "data"
    _write_json(data_dir / "documents.json", list(result.documents))
    _write_json(data_dir / "values.json", list(result.values))
    _write_json(data_dir / "citations.json", list(result.citations))
    _write_json(data_dir / "metrics.json", result.metrics)
    _write_json(data_dir / "benchmark.json", list(result.benchmark))
    return result
