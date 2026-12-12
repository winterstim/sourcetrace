import gzip
import hashlib
import io
import json
from pathlib import Path

import pymupdf
import pytesseract
import pytest
from PIL import Image
from pydantic import ValidationError
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle

from core_verify import (
    DocumentParseError,
    ParsedDocument,
    ParsedPage,
    compute_tokens_sha256,
    format_page_tokens,
    parse_document,
    read_cached_document,
    write_cached_document,
)
from core_verify.tokens import default_cache_dir, resolve_safe_output_path


def _hex_id(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _make_reportlab_pdf(path: Path) -> None:
    c = canvas.Canvas(str(path), pagesize=letter)
    c.setFont("Helvetica", 12)
    c.drawString(72, 720, "Quarterly Operations Summary 2026")
    c.drawString(72, 690, "Total Revenue: $1,234.50 USD")
    c.drawString(72, 660, "Report Date: 2026-03-15")
    c.showPage()
    c.setFont("Helvetica", 12)
    c.drawString(72, 720, "Page Two Appendix Figures (in millions)")
    c.drawString(72, 690, "Operating Cost: (450.25)")
    c.save()


def _make_rotated_native_reportlab_pdf(path: Path, rotation: int) -> None:
    c = canvas.Canvas(str(path), pagesize=(400, 600))
    c.setPageRotation(rotation)
    # Keep text within 400x400 so ReportLab's swapped MediaBox does not clip at 90/270
    c.setFont("Helvetica-Bold", 16)
    c.drawString(48, 320, "HEADER_MARKER")
    c.setFont("Helvetica", 12)
    c.drawString(48, 240, "Body reference statement with over thirty characters.")
    c.drawString(48, 80, "FOOTER_MARKER")
    c.save()


def _make_table_heavy_pdf(path: Path) -> None:
    doc = SimpleDocTemplate(str(path), pagesize=letter)
    rows_p1 = [
        ["Category", "Region", "Q1 Amount", "Q2 Amount"],
        ["Hardware", "North", "1,200.00", "1,350.00"],
        ["Services", "South", "800.00", "920.50"],
        ["Support", "West", "", "410.00"],
    ]
    rows_p2 = [
        ["Account", "Units", "Variance"],
        ["Operations", "150", "(45.00)"],
        ["Logistics", "210", "112.25"],
    ]
    style = TableStyle(
        [
            ("GRID", (0, 0), (-1, -1), 1.0, colors.black),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
        ]
    )
    t1 = Table(rows_p1, colWidths=[110, 90, 90, 90])
    t1.setStyle(style)
    t2 = Table(rows_p2, colWidths=[140, 80, 90])
    t2.setStyle(style)
    doc.build([t1, t2])


def _make_rotated_scanned_pdf_reportlab_pillow(path: Path, cw_rotate_deg: int) -> None:
    upright_pdf = path.with_suffix(".upright.pdf")
    c = canvas.Canvas(str(upright_pdf), pagesize=letter)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(60, 720, "NORTHWIND LOGISTICS QUARTERLY REPORT")
    c.setFont("Helvetica", 14)
    lines = [
        "Reference Code: NW-2026-8841",
        "Net Settlement Amount: $4,567.89",
        "Effective Date: 2026-04-10",
        "All figures verified under standard audit controls.",
        "Distribution Center: Seattle Hub 04",
        "Please retain this confirmation for your records.",
        "Section B: Regional Settlement Breakdown",
        "Primary Ledger Code: NL-9042-WEST",
        "Quarterly Volume Index: 14,220 Units",
        "Closing Audit Status: Confirmed Upright",
    ]
    for idx, line in enumerate(lines):
        c.drawString(60, 680 - idx * 34, line)
    c.drawString(60, 120, "FOOTER_CONFIRMATION_LINE")
    c.save()

    src_doc = pymupdf.open(str(upright_pdf))
    upright_img = src_doc[0].get_pixmap(dpi=200, alpha=False).pil_image()
    src_doc.close()
    upright_pdf.unlink(missing_ok=True)

    if cw_rotate_deg == 90:
        rotated_img = upright_img.transpose(Image.Transpose.ROTATE_270)
    elif cw_rotate_deg == 180:
        rotated_img = upright_img.transpose(Image.Transpose.ROTATE_180)
    elif cw_rotate_deg == 270:
        rotated_img = upright_img.transpose(Image.Transpose.ROTATE_90)
    else:
        rotated_img = upright_img

    buf = io.BytesIO()
    rotated_img.save(buf, format="PNG")
    buf.seek(0)

    w_pt = rotated_img.width * 72.0 / 200.0
    h_pt = rotated_img.height * 72.0 / 200.0
    scan_canvas = canvas.Canvas(str(path), pagesize=(w_pt, h_pt))
    scan_canvas.drawImage(ImageReader(buf), 0, 0, width=w_pt, height=h_pt)
    scan_canvas.save()


def test_parse_native_pdf_with_png_and_cache(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    _make_reportlab_pdf(pdf_path)
    png_dir = tmp_path / "pngs"
    cache_dir = tmp_path / "cache"
    doc_id = "a" * 64

    parsed = parse_document(pdf_path, doc_id, render_png_dir=png_dir, cache_dir=cache_dir)

    assert isinstance(parsed, ParsedDocument)
    assert parsed.doc_id == doc_id
    assert parsed.mime_type == "application/pdf"
    assert parsed.page_count == 2
    assert parsed.cache_path == str(cache_dir / f"{doc_id}.json.gz")

    p1 = parsed.pages[0]
    assert p1.page_num == 1
    assert p1.rotation_applied == 0
    assert p1.ocr_used is False
    assert p1.ocr_confidence is None
    assert p1.tokens[0].token_id == "p1_t0000"
    assert "Quarterly" in p1.text
    assert "$1,234.50" in p1.text
    assert p1.tokens_sha256 == compute_tokens_sha256(p1.tokens)
    assert p1.image_path is not None and Path(p1.image_path).exists()

    p2 = parsed.pages[1]
    assert p2.page_num == 2
    assert p2.tokens[0].token_id == "p2_t0000"
    assert "(450.25)" in p2.text

    formatted = format_page_tokens(p1)
    assert "[p1_t0000]Quarterly" in formatted
    assert "\n" in formatted

    cached = read_cached_document(Path(parsed.cache_path))
    assert cached == parsed

    with gzip.open(parsed.cache_path, "rt", encoding="utf-8") as fh:
        raw_payload = json.loads(fh.read())
    assert raw_payload["doc_id"] == doc_id
    assert raw_payload["page_count"] == 2


def test_parse_uses_data_dir_default_cache_and_roundtrips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data_root"))
    pdf_path = tmp_path / "sample.pdf"
    _make_reportlab_pdf(pdf_path)
    doc_id = "f" * 64

    parsed = parse_document(pdf_path, doc_id)
    expected_cache = tmp_path / "data_root" / "extract" / "pages" / f"{doc_id}.json.gz"
    assert parsed.cache_path == str(expected_cache)
    assert expected_cache.exists()
    assert read_cached_document(expected_cache) == parsed

    alt_dir = tmp_path / "alt_cache"
    written = write_cached_document(parsed, alt_dir)
    assert written == alt_dir / f"{doc_id}.json.gz"
    assert read_cached_document(written).cache_path == str(written)


def test_parse_table_heavy_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "tables.pdf"
    _make_table_heavy_pdf(pdf_path)
    parsed = parse_document(pdf_path, "b" * 64, cache_dir=tmp_path / "cache")

    assert parsed.page_count == 1
    tables = parsed.pages[0].tables
    assert len(tables) == 2
    assert tables[0][0] == ["Category", "Region", "Q1 Amount", "Q2 Amount"]
    assert tables[0][1] == ["Hardware", "North", "1,200.00", "1,350.00"]
    assert tables[0][3] == ["Support", "West", "", "410.00"]
    assert tables[1][0] == ["Account", "Units", "Variance"]
    assert tables[1][1] == ["Operations", "150", "(45.00)"]


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_parse_rotated_native_pdf_aligns_bbox_to_upright_png(
    tmp_path: Path,
    rotation: int,
) -> None:
    pdf_path = tmp_path / f"rot_{rotation}.pdf"
    _make_rotated_native_reportlab_pdf(pdf_path, rotation)

    png_dir = tmp_path / "pngs"
    parsed = parse_document(
        pdf_path,
        _hex_id(f"rot_{rotation}"),
        render_png_dir=png_dir,
        cache_dir=tmp_path / "cache",
    )

    p1 = parsed.pages[0]
    assert p1.rotation_applied == rotation
    assert p1.ocr_used is False
    assert p1.image_path is not None

    for tok in p1.tokens:
        x0, y0, x1, y1 = tok.bbox_norm
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0

    header_tok = next(t for t in p1.tokens if t.text == "HEADER_MARKER")
    footer_tok = next(t for t in p1.tokens if t.text == "FOOTER_MARKER")

    with Image.open(p1.image_path) as img:
        w, h = img.size
        gray = img.convert("L")
        assert pytest.approx(w / h, rel=0.02) == p1.width_pt / p1.height_pt

        for marker in (header_tok, footer_tok):
            x0 = max(0, int(marker.bbox_norm[0] * w) - 2)
            y0 = max(0, int(marker.bbox_norm[1] * h) - 2)
            x1 = min(w, int(marker.bbox_norm[2] * w) + 2)
            y1 = min(h, int(marker.bbox_norm[3] * h) + 2)
            min_pixel = gray.crop((x0, y0, x1, y1)).getextrema()[0]
            assert isinstance(min_pixel, int | float)
            assert min_pixel < 128


@pytest.mark.parametrize("cw_rot", [0, 90, 180, 270])
def test_parse_rotated_scanned_pdf_reportlab_pillow_osd_and_upright_png(
    tmp_path: Path,
    cw_rot: int,
) -> None:
    pdf_path = tmp_path / f"scan_{cw_rot}.pdf"
    _make_rotated_scanned_pdf_reportlab_pillow(pdf_path, cw_rot)
    png_dir = tmp_path / "pngs"

    parsed = parse_document(
        pdf_path,
        _hex_id(f"scan_{cw_rot}"),
        render_png_dir=png_dir,
        cache_dir=tmp_path / "cache",
    )

    p1 = parsed.pages[0]
    assert p1.ocr_used is True
    assert p1.ocr_confidence is not None and p1.ocr_confidence > 50.0
    assert p1.image_path is not None and Path(p1.image_path).exists()
    assert "NORTHWIND" in p1.text.upper()
    assert len(p1.tokens) >= 15

    for tok in p1.tokens:
        x0, y0, x1, y1 = tok.bbox_norm
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0

    with Image.open(p1.image_path) as upright_png:
        png_w, png_h = upright_png.size
        assert png_w < png_h
        assert p1.width_pt < p1.height_pt
        osd = pytesseract.image_to_osd(upright_png, output_type=pytesseract.Output.DICT)
        assert int(osd.get("rotate", 0)) == 0

    header_tok = next(t for t in p1.tokens if "NORTHWIND" in t.text.upper())
    footer_tok = next(t for t in p1.tokens if "FOOTER" in t.text.upper())
    assert header_tok.bbox_norm[1] < footer_tok.bbox_norm[1]


def test_parse_tiny_image_pdf_handles_osd_error_gracefully(tmp_path: Path) -> None:
    img = Image.new("RGB", (80, 40), "white")
    img_path = tmp_path / "tiny.png"
    img.save(img_path, format="PNG")

    pdf_path = tmp_path / "tiny_scan.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=80, height=40)
    page.insert_image(page.rect, filename=str(img_path))
    doc.save(str(pdf_path))
    doc.close()

    parsed = parse_document(pdf_path, "c" * 64, cache_dir=tmp_path / "cache")
    assert parsed.pages[0].ocr_used is True
    assert parsed.pages[0].rotation_applied == 0
    assert parsed.pages[0].ocr_confidence == 0.0


def test_parse_complex_html_strips_scripts_styles_and_extracts_tables(tmp_path: Path) -> None:
    html_path = tmp_path / "complex_report.html"
    html_path.write_text(
        """<!DOCTYPE html>
<html>
<head>
  <style>
    body { color: #111; font-family: sans-serif; }
    .hidden { display: none; }
  </style>
  <script>
    window.__SCRIPT_PAYLOAD__ = "ignored_script_payload";
    function leakedJs() { return "do_not_parse"; }
  </script>
  <noscript>Noscript fallback text must also be stripped</noscript>
</head>
<body>
  <h1>Consolidated Quarterly Statement</h1>
  <p>Reporting Period: 2026-06-30 &mdash; Currency: USD</p>
  <script>const inlineTrap = "SCRIPT_TRAP_VALUE";</script>
  <table id="summary">
    <thead>
      <tr><th>Category</th><th>Q1&nbsp;Amount</th><th>Q2 Amount</th></tr>
    </thead>
    <tbody>
      <tr><td>Cloud Infrastructure</td><td>2,500.00</td><td>2,850.00</td></tr>
      <tr><td>Managed Services</td><td>1,100.00</td><td>(150.00)</td></tr>
    </tbody>
  </table>
  <table id="notes">
    <tr><th>Note</th><th>Detail</th></tr>
    <tr><td>Scale</td><td>All figures in thousands</td></tr>
  </table>
</body>
</html>
""",
        encoding="utf-8",
    )

    png_dir = tmp_path / "pngs"
    parsed = parse_document(
        html_path, "d" * 64, render_png_dir=png_dir, cache_dir=tmp_path / "cache"
    )

    assert parsed.mime_type == "text/html"
    assert parsed.page_count == 1
    p1 = parsed.pages[0]
    assert "__SCRIPT_PAYLOAD__" not in p1.text
    assert "do_not_parse" not in p1.text
    assert "SCRIPT_TRAP_VALUE" not in p1.text
    assert "Noscript fallback" not in p1.text
    assert "font-family" not in p1.text
    assert "Consolidated Quarterly Statement" in p1.text
    assert len(p1.tables) == 2
    assert p1.tables[0] == [
        ["Category", "Q1 Amount", "Q2 Amount"],
        ["Cloud Infrastructure", "2,500.00", "2,850.00"],
        ["Managed Services", "1,100.00", "(150.00)"],
    ]
    assert p1.tables[1] == [
        ["Note", "Detail"],
        ["Scale", "All figures in thousands"],
    ]
    assert p1.image_path is not None and Path(p1.image_path).exists()

    for idx, tok in enumerate(p1.tokens):
        x0, y0, x1, y1 = tok.bbox_norm
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0
        for other in p1.tokens[idx + 1 :]:
            ox0, oy0, ox1, oy1 = other.bbox_norm
            disjoint = x1 <= ox0 or ox1 <= x0 or y1 <= oy0 or oy1 <= y0
            assert disjoint


def test_parse_rejects_empty_missing_truncated_and_non_pdf_html_files(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"

    missing = tmp_path / "missing.pdf"
    with pytest.raises(DocumentParseError):
        parse_document(missing, "e" * 64, cache_dir=cache_dir)

    subdir = tmp_path / "a_directory.pdf"
    subdir.mkdir()
    with pytest.raises(DocumentParseError):
        parse_document(subdir, "e" * 64, cache_dir=cache_dir)

    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    with pytest.raises(DocumentParseError):
        parse_document(empty_pdf, "e" * 64, cache_dir=cache_dir)

    empty_html = tmp_path / "empty.html"
    empty_html.write_bytes(b"")
    with pytest.raises(DocumentParseError):
        parse_document(empty_html, "e" * 64, cache_dir=cache_dir)

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\nnot valid pdf objects at all")
    with pytest.raises(DocumentParseError):
        parse_document(corrupt_pdf, "e" * 64, cache_dir=cache_dir)

    valid_pdf = tmp_path / "valid.pdf"
    _make_reportlab_pdf(valid_pdf)
    raw_bytes = valid_pdf.read_bytes()
    truncated_pdf = tmp_path / "truncated.pdf"
    truncated_pdf.write_bytes(raw_bytes[: len(raw_bytes) // 3])
    with pytest.raises(DocumentParseError):
        parse_document(truncated_pdf, "e" * 64, cache_dir=cache_dir)

    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_text("Plain text pretending to be a PDF", encoding="utf-8")
    with pytest.raises(DocumentParseError):
        parse_document(fake_pdf, "e" * 64, cache_dir=cache_dir)

    plain_txt = tmp_path / "notes.txt"
    plain_txt.write_text("Plain text document", encoding="utf-8")
    with pytest.raises(DocumentParseError):
        parse_document(plain_txt, "e" * 64, cache_dir=cache_dir)

    json_file = tmp_path / "payload.json"
    json_file.write_text('{"amount": 100}', encoding="utf-8")
    with pytest.raises(DocumentParseError):
        parse_document(json_file, "e" * 64, cache_dir=cache_dir)

    binary_file = tmp_path / "blob.bin"
    binary_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    with pytest.raises(DocumentParseError):
        parse_document(binary_file, "e" * 64, cache_dir=cache_dir)


@pytest.mark.parametrize(
    "bad_doc_id",
    [
        "../escape",
        "/abs/path",
        "a" * 63,
        "A" * 64,
        "g" * 64,
        ("a" * 64) + "\n",
    ],
)
def test_rejects_invalid_doc_id_and_traversal(tmp_path: Path, bad_doc_id: str) -> None:
    html_path = tmp_path / "doc.html"
    html_path.write_text("<html><body><p>Hello</p></body></html>", encoding="utf-8")

    with pytest.raises(DocumentParseError):
        parse_document(html_path, bad_doc_id, cache_dir=tmp_path / "cache")

    with pytest.raises(ValidationError):
        ParsedDocument(
            doc_id=bad_doc_id,
            mime_type="text/html",
            page_count=1,
            pages=[
                ParsedPage(
                    page_num=1,
                    width_pt=612.0,
                    height_pt=792.0,
                    rotation_applied=0,
                    ocr_used=False,
                    ocr_confidence=None,
                    text="",
                    tokens=[],
                    tables=[],
                    tokens_sha256=compute_tokens_sha256([]),
                )
            ],
        )

    valid_doc = ParsedDocument(
        doc_id="a" * 64,
        mime_type="text/html",
        page_count=1,
        pages=[
            ParsedPage(
                page_num=1,
                width_pt=612.0,
                height_pt=792.0,
                rotation_applied=0,
                ocr_used=False,
                ocr_confidence=None,
                text="",
                tokens=[],
                tables=[],
                tokens_sha256=compute_tokens_sha256([]),
            )
        ],
    ).model_copy(update={"doc_id": bad_doc_id})
    with pytest.raises(DocumentParseError):
        write_cached_document(valid_doc, tmp_path / "cache")


def test_resolve_safe_output_path_blocks_escape(tmp_path: Path) -> None:
    with pytest.raises(DocumentParseError):
        resolve_safe_output_path(tmp_path, "../outside.png")
    with pytest.raises(DocumentParseError):
        resolve_safe_output_path(tmp_path, "/etc/passwd")
    with pytest.raises(DocumentParseError):
        resolve_safe_output_path(tmp_path, ".")


def test_parse_html_nested_tables_not_duplicated(tmp_path: Path) -> None:
    html_path = tmp_path / "nested.html"
    html_path.write_text(
        """<!DOCTYPE html>
<html><body>
  <table>
    <tr><th>OuterA</th><th>OuterB</th></tr>
    <tr>
      <td>Row1</td>
      <td>
        <table>
          <tr><td>Inner1</td><td>Inner2</td></tr>
        </table>
      </td>
    </tr>
  </table>
</body></html>""",
        encoding="utf-8",
    )
    parsed = parse_document(html_path, _hex_id("nested"), cache_dir=tmp_path / "cache")
    tables = parsed.pages[0].tables
    assert len(tables) == 2
    assert tables[0][0] == ["OuterA", "OuterB"]
    assert len(tables[0]) == 2
    assert tables[1] == [["Inner1", "Inner2"]]


def test_sniffing_rejects_non_html_xml_without_html_extension(tmp_path: Path) -> None:
    xml_path = tmp_path / "payload.dat"
    xml_path.write_text("<svg><text>Not HTML</text></svg>", encoding="utf-8")
    with pytest.raises(DocumentParseError):
        parse_document(xml_path, _hex_id("svg"), cache_dir=tmp_path / "cache")


def test_read_cached_document_enforces_max_bytes(tmp_path: Path) -> None:
    html_path = tmp_path / "small.html"
    html_path.write_text("<html><body><p>Small document text</p></body></html>", encoding="utf-8")
    parsed = parse_document(html_path, _hex_id("capped"), cache_dir=tmp_path / "cache")
    assert parsed.cache_path is not None
    with pytest.raises(DocumentParseError):
        read_cached_document(Path(parsed.cache_path), max_bytes=32)


def test_parse_rejects_oversized_raster_budget(tmp_path: Path) -> None:
    pdf_path = tmp_path / "huge_page.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=6000, height=6000)
    page.insert_text((100, 100), "Oversized page content exceeding thirty characters.", fontsize=14)
    doc.save(str(pdf_path))
    doc.close()

    with pytest.raises(DocumentParseError, match="pixel limit"):
        parse_document(
            pdf_path,
            _hex_id("huge"),
            render_png_dir=tmp_path / "pngs",
            cache_dir=tmp_path / "cache",
        )


def test_parse_rejects_excessive_pdf_page_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import core_verify.parser as parser_mod

    pdf_path = tmp_path / "three_pages.pdf"
    doc = pymupdf.open()
    for i in range(3):
        p = doc.new_page(width=200, height=200)
        p.insert_text((20, 40), f"Page {i + 1} has enough text characters here.", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()

    monkeypatch.setattr(parser_mod, "MAX_PDF_PAGES", 2)
    with pytest.raises(DocumentParseError, match="page count"):
        parse_document(pdf_path, _hex_id("pages"), cache_dir=tmp_path / "cache")


def test_parse_rejects_oversized_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import core_verify.parser as parser_mod

    html_path = tmp_path / "big.html"
    html_path.write_text("<html><body><p>Hello world content</p></body></html>", encoding="utf-8")
    monkeypatch.setattr(parser_mod, "MAX_HTML_BYTES", 10)
    with pytest.raises(DocumentParseError, match="byte limit"):
        parse_document(html_path, _hex_id("oversize"), cache_dir=tmp_path / "cache")


def test_default_cache_dir_resolves_dotenv_and_env_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    assert default_cache_dir() == Path("./data/extract/pages")

    dotenv_root = tmp_path / "dotenv_data"
    (tmp_path / ".env").write_text(
        f"DATA_DIR={dotenv_root}\nUNRELATED_KEY=ignored\n",
        encoding="utf-8",
    )
    assert default_cache_dir() == dotenv_root / "extract" / "pages"

    env_root = tmp_path / "env_data"
    monkeypatch.setenv("DATA_DIR", str(env_root))
    assert default_cache_dir() == env_root / "extract" / "pages"


def test_html_differing_only_by_trailing_bot_script_has_identical_tokens(tmp_path: Path) -> None:
    body = (
        "<html><head><title>10-K</title></head><body>"
        "<p>Revenue</p><table><tr><td>Total</td><td>1,234</td></tr></table>"
    )

    def render(src: str) -> Path:
        path = tmp_path / f"{src.strip('/').replace('/', '_')}.html"
        path.write_text(
            f'{body}<script type="text/javascript"  src="{src}"></script></body></html>',
            encoding="utf-8",
        )
        return path

    first = parse_document(render("/aaaa/bbbb"), "a" * 64, cache_dir=tmp_path / "c1")
    second = parse_document(render("/Zz9_-/Qq"), "a" * 64, cache_dir=tmp_path / "c2")

    assert first.pages[0].tokens == second.pages[0].tokens
    assert first.pages[0].tokens
    assert compute_tokens_sha256(first.pages[0].tokens) == compute_tokens_sha256(
        second.pages[0].tokens
    )
