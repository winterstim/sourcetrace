"""HTML token boxes lie on the glyphs the rendered page shows for them."""

import itertools
import warnings
from pathlib import Path

import pytest
from PIL import Image, ImageFont

from core_verify import ParsedDocument, ParsedPage, parse_document, verify_extraction
from core_verify.html_layout import FONT_SIZES, PAGE_H_PX, PAGE_W_PX, layout_font
from core_verify.models import FieldCandidate, TokenCitation

_DOC_ID = "ab" * 32

_STATEMENT = """
<html><body>
<p>Segment revenue for the quarter.</p>
<table>
 <tr><td>(In millions)</td><td></td><td>2026</td><td></td><td>2025</td></tr>
 <tr><td>Revenue</td><td>$</td><td>76,795</td><td>$</td><td>61,672</td></tr>
 <tr><td>Cost of revenue</td><td></td><td>23,887</td><td></td><td>17,701</td></tr>
 <tr><td>Operating income</td><td>$</td><td>40,558</td><td>$</td><td>32,718</td></tr>
</table>
<p>Total revenue grew 25 percent.</p>
</body></html>
"""


def _parse(tmp_path: Path, html: str = _STATEMENT) -> tuple[ParsedDocument, Path]:
    path = tmp_path / "doc.html"
    path.write_text(html, encoding="utf-8")
    png_dir = tmp_path / "png"
    doc = parse_document(path, _DOC_ID, render_png_dir=png_dir, cache_dir=tmp_path / "cache")
    return doc, png_dir


def _crop(page: ParsedPage, bbox: tuple[float, float, float, float]) -> Image.Image:
    assert page.image_path is not None
    image = Image.open(page.image_path).convert("L")
    assert image.size == (PAGE_W_PX, PAGE_H_PX)
    x0, y0, x1, y1 = bbox
    return image.crop(
        (
            int(x0 * PAGE_W_PX),
            int(y0 * PAGE_H_PX),
            int(x1 * PAGE_W_PX) + 1,
            int(y1 * PAGE_H_PX) + 1,
        )
    )


def _ink_columns(crop: Image.Image) -> list[int]:
    width, height = crop.size
    pixels = crop.load()
    assert pixels is not None
    return [x for x in range(width) if any(pixels[x, y] < 160 for y in range(height))]


def _token(page: ParsedPage, text: str, nth: int = 0) -> int:
    hits = [i for i, t in enumerate(page.tokens) if t.text == text]
    return hits[nth]


def test_number_box_lies_on_its_glyphs_and_is_narrow(tmp_path: Path) -> None:
    doc, _ = _parse(tmp_path)
    page = doc.pages[0]
    assert page.bbox_precision == "token"
    token = page.tokens[_token(page, "76,795")]
    x0, _y0, x1, _y1 = token.bbox_norm
    assert x1 - x0 < 0.08, "a five-digit number must not span the page"
    crop = _crop(page, token.bbox_norm)
    columns = _ink_columns(crop)
    assert columns, "the box covers background only"
    # Ink starts and ends within a couple of pixels of the box edges, on both sides.
    assert columns[0] <= 2
    assert crop.size[0] - 1 - columns[-1] <= 3
    # Nearly every pixel column of the box carries part of a glyph or the gap between digits.
    assert len(columns) >= 0.6 * crop.size[0]


def test_every_token_box_holds_ink_and_neighbours_do_not_overlap(tmp_path: Path) -> None:
    doc, _ = _parse(tmp_path)
    page = doc.pages[0]
    for token in page.tokens:
        assert _ink_columns(_crop(page, token.bbox_norm)), token.text
    by_line: dict[float, list[tuple[float, float]]] = {}
    for token in page.tokens:
        by_line.setdefault(token.bbox_norm[1], []).append((token.bbox_norm[0], token.bbox_norm[2]))
    for spans in by_line.values():
        spans.sort()
        for (_a0, a1), (b0, _b1) in itertools.pairwise(spans):
            assert a1 <= b0 + 1e-9


def test_cells_of_a_table_row_share_one_line_in_order(tmp_path: Path) -> None:
    doc, _ = _parse(tmp_path)
    page = doc.pages[0]
    row = [page.tokens[_token(page, w)] for w in ("Revenue", "76,795", "61,672")]
    assert len({t.bbox_norm[1] for t in row}) == 1, "revenue cells must sit on one line"
    xs = [t.bbox_norm[0] for t in row]
    assert xs == sorted(xs)
    assert "Revenue $ 76,795 $ 61,672" in page.text
    # The gap between cells is wider than the gap between words of one cell.
    gap_cells = row[1].bbox_norm[0] - row[0].bbox_norm[2]
    cost, of = (page.tokens[_token(page, w)] for w in ("Cost", "of"))
    assert gap_cells > of.bbox_norm[0] - cost.bbox_norm[2] > 0


def test_token_ids_follow_word_order_and_layouts_cover_the_cells(tmp_path: Path) -> None:
    doc, _ = _parse(tmp_path)
    page = doc.pages[0]
    assert [t.token_id for t in page.tokens] == [f"p1_t{i:04d}" for i in range(len(page.tokens))]
    words = " ".join(t.text for t in page.tokens).split()
    assert words == page.text.split()
    assert page.table_layouts is not None
    cells = [cell for row in page.table_layouts[0].cells for cell in row]
    revenue_cell = next(c for c in cells if page.tokens[c[0]].text == "76,795")
    assert revenue_cell[1] - revenue_cell[0] == 1


def test_layout_is_deterministic(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first, _ = _parse(tmp_path / "a")
    second, _ = _parse(tmp_path / "b")
    assert first.pages[0].tokens_sha256 == second.pages[0].tokens_sha256


def test_long_prose_wraps_inside_the_page(tmp_path: Path) -> None:
    sentence = " ".join(f"word{i}" for i in range(400))
    doc, _ = _parse(tmp_path, f"<html><body><p>{sentence}</p></body></html>")
    page = doc.pages[0]
    assert len(page.tokens) == 400
    assert all(t.bbox_norm[2] <= 1.0 and t.bbox_norm[3] <= 1.0 for t in page.tokens)
    assert len({t.bbox_norm[1] for t in page.tokens}) > 1
    for token in (page.tokens[0], page.tokens[199], page.tokens[399]):
        assert _ink_columns(_crop(page, token.bbox_norm))


def test_verified_html_field_is_token_precise_and_old_pages_read_as_line(tmp_path: Path) -> None:
    doc, _ = _parse(tmp_path)
    page = doc.pages[0]
    index = _token(page, "76,795")
    candidate = FieldCandidate(
        field_path="amount",
        value="76795",
        value_type="number",
        citation=TokenCitation(
            page_num=1, token_ids=[page.tokens[index].token_id], source_quote="76,795"
        ),
    )
    report = verify_extraction(doc, [candidate])
    assert [v.bbox_precision for v in report.verified] == ["token"]
    legacy = page.model_dump(exclude={"bbox_precision"})
    assert ParsedPage.model_validate(legacy).bbox_precision == "line"


def test_no_xml_as_html_warning_for_inline_xbrl(tmp_path: Path) -> None:
    html = "<?xml version='1.0' encoding='ASCII'?>\n<html xmlns='http://www.w3.org/1999/xhtml'>"
    html += "<body><p>FORM 10-Q</p></body></html>"
    path = tmp_path / "x.html"
    path.write_text(html, encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        doc = parse_document(path, _DOC_ID, cache_dir=tmp_path / "cache")
    assert doc.pages[0].tokens[0].text == "FORM"


@pytest.mark.parametrize("size", [6, 12])
def test_layout_font_is_bundled_and_sized(size: int) -> None:
    from core_verify.html_layout import layout_font

    assert layout_font(size).getlength("0123456789") > 0


@pytest.mark.parametrize("size", FONT_SIZES)
def test_layout_font_uses_the_basic_engine_on_every_host(size: int) -> None:
    font = layout_font(size)
    assert font.layout_engine == ImageFont.Layout.BASIC
    assert font.size == size
