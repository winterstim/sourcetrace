import json
import re
from pathlib import Path

import pytest
from conftest import Seeder

from report.build import build_report
from report.config import ReportSettings
from report.facts import anchor_ids
from report.models import Fact
from report.site_pages import TEMPLATES_DIR


@pytest.fixture
def built(report_settings: ReportSettings, seed: Seeder) -> tuple[Path, str]:
    doc = seed.full_dataset()
    build_report(report_settings, target="html")
    return report_settings.dist_dir / "site", doc


def _json(path: Path) -> list[dict[str, object]]:
    return json.loads(path.read_text())  # type: ignore[no-any-return]


def test_data_contract_files_exist_and_agree(built: tuple[Path, str]) -> None:
    site, doc = built
    data = site / "data"
    for name in ("documents", "values", "citations", "metrics", "benchmark"):
        assert (data / f"{name}.json").is_file()
    values = _json(data / "values.json")
    citations = _json(data / "citations.json")
    documents = _json(data / "documents.json")
    assert len(values) == 3 and len(citations) == 3 and len(documents) == 2
    assert {c["value_id"] for c in citations} == {v["value_id"] for v in values}
    metrics = json.loads((data / "metrics.json").read_text())
    assert metrics["verified_values"] == 3
    assert metrics["bbox_coverage"] == 1.0
    assert metrics["reconciliation_conserved"] == metrics["reconciliation_batches"] == 1
    assert metrics["review_backlog"] == 2
    benchmark = _json(data / "benchmark.json")
    assert benchmark[0]["model_id"] == "model-x"
    total = next(c for c in citations if c["doc_id"] == doc and c["page_num"] == 1)
    assert total["rect"] == {"x": 0.62, "y": 0.81, "width": 0.16, "height": 0.03}


def test_page_images_are_webp_assets(built: tuple[Path, str]) -> None:
    site, doc = built
    assert (site / "assets" / "pages" / f"{doc}_p1.webp").is_file()
    assert (site / "assets" / "pages" / f"{doc}_p2.webp").is_file()
    assert not list(site.rglob("*.png"))


def test_document_page_has_highlight_rects_and_value_links(built: tuple[Path, str]) -> None:
    site, doc = built
    html = (site / "docs" / f"{doc}.html").read_text()
    assert '<rect id="f-invoice.total"' in html
    assert 'x="0.620000" y="0.810000" width="0.160000" height="0.030000"' in html
    assert 'href="#f-invoice.total"' in html
    assert f"../assets/pages/{doc}_p1.webp" in html
    # every page image can be opened at full size in a new tab
    for page in (1, 2):
        link = f'<a class="zoom" href="../assets/pages/{doc}_p{page}.webp" target="_blank"'
        assert link in html


def test_index_has_every_section_and_no_upload(built: tuple[Path, str]) -> None:
    site, _ = built
    html = (site / "index.html").read_text()
    for section in ("first-screen", "documents", "benchmark", "review-queue", "connect"):
        assert f'id="{section}"' in html
    assert "values verified under the current rules" in html
    assert 'class="hit"' in html
    assert "curl -X POST" in html and "document.verified" in html
    assert 'type="file"' not in html and "<form" not in html
    assert "model-x" in html


def test_templates_hold_no_logic_beyond_loops(built: tuple[Path, str]) -> None:
    del built
    forbidden = re.compile(
        r"\{%-?\s*(set|macro|call|filter)\b|\|\s*(round|sum|length|format|float)"
    )
    for template in TEMPLATES_DIR.glob("*.j2"):
        assert not forbidden.search(template.read_text()), template.name


def test_html_escapes_values(report_settings: ReportSettings, seed: Seeder) -> None:
    doc = seed.document("x")
    seed.value(doc, "invoice.note", "<script>alert(1)</script>")
    build_report(report_settings, target="html")
    html = (report_settings.dist_dir / "site" / "docs" / f"{doc}.html").read_text()
    assert "<script>alert(1)" not in html
    assert "&lt;script&gt;" in html


def test_proof_link_script_matches_anchor_scheme() -> None:
    script = (TEMPLATES_DIR / "proof-link.js").read_text()
    assert ".html#" in script and "f-" in script and "docs/" in script


def test_duplicate_field_paths_get_unique_anchors() -> None:
    from datetime import UTC, datetime

    def fact(path: str) -> Fact:
        return Fact(
            "e",
            "d" * 64,
            "t",
            path,
            "v",
            "v",
            None,
            "c",
            1,
            (0.1, 0.1, 0.2, 0.2),
            "exact",
            1.0,
            None,
            datetime.now(UTC),
        )

    assert anchor_ids([fact("a b"), fact("a b"), fact("c")]) == ["f-a_b", "f-a_b~2", "f-c"]


def test_metadata_value_is_labelled_honestly_and_not_counted_as_highlighted(
    report_settings: ReportSettings, seed: Seeder
) -> None:
    doc = seed.document("sec")
    seed.value(doc, "total_revenue", "482.5")
    seed.metadata_value(doc, "cik", "0000900001")
    build_report(report_settings, target="html")
    site = report_settings.dist_dir / "site"
    values = {v["field_path"]: v for v in _json(site / "data" / "values.json")}
    assert values["cik"]["provenance"] == "metadata" and values["cik"]["page_num"] is None
    assert values["total_revenue"]["provenance"] == "document"
    metrics = json.loads((site / "data" / "metrics.json").read_text())
    assert metrics["verified_values"] == 2 and metrics["citations"] == 1
    assert metrics["metadata_values"] == 1 and metrics["bbox_coverage"] == 1.0
    assert len(_json(site / "data" / "citations.json")) == 1
    page = (site / "docs" / f"{doc}.html").read_text()
    assert "from SEC EDGAR metadata" in page
    assert 'title="SEC EDGAR metadata (accession 0000900001-26-000010, form 10-K)"' in page
    assert 'href="#f-cik"' not in page
    index = (site / "index.html").read_text()
    assert "values taken from SEC EDGAR metadata" in index
