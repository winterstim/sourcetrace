import io
import re
import warnings
from pathlib import Path
from typing import Literal

import pdfplumber
import pymupdf
import pytesseract
from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning
from pdfminer.psexceptions import PSException
from PIL import Image, ImageDraw

from core_verify.html_layout import (
    MARGIN_X_PX,
    PAGE_H_PX,
    PAGE_W_PX,
    HtmlPageLayout,
    layout_font,
    layout_html_lines,
)
from core_verify.html_split import (
    CARRIED_SCALE_PREFIX,
    DEFAULT_HTML_PAGE_MAX_CHARS,
    WordLayout,
    lines_of_element,
    split_html_pages,
    tables_with_layouts,
)
from core_verify.models import (
    DocumentParseError,
    PageToken,
    ParsedDocument,
    ParsedPage,
    RotationDeg,
    TableLayout,
    validate_doc_id,
)
from core_verify.tokens import (
    atomic_write_bytes,
    clamp_bbox,
    compute_tokens_sha256,
    default_cache_dir,
    make_token_id,
    resolve_safe_output_path,
    write_cached_document,
)

_MIN_NATIVE_CHARS = 30
_PDF_MAGIC = b"%PDF-"
_HTML_SNIFF_PREFIXES = (b"<!doctype html", b"<html", b"<head", b"<body")
_TESSERACT_TIMEOUT_S = 30
_LETTER_WIDTH_PT = 612.0
_LETTER_HEIGHT_PT = 792.0

MAX_PDF_BYTES = 50 * 1024 * 1024
MAX_HTML_BYTES = 25 * 1024 * 1024
MAX_PDF_PAGES = 500
MAX_RASTER_PIXELS = 85_000_000


def _normalize_rotation(deg: int) -> RotationDeg:
    mod = deg % 360
    if mod == 90:
        return 90
    if mod == 180:
        return 180
    if mod == 270:
        return 270
    return 0


def _detect_mime_type(file_path: Path) -> Literal["application/pdf", "text/html"]:
    if not file_path.exists() or not file_path.is_file():
        raise DocumentParseError(f"Document file does not exist: {file_path}")
    file_size = file_path.stat().st_size
    if file_size == 0:
        raise DocumentParseError(f"Document file is empty: {file_path}")

    with file_path.open("rb") as fh:
        head = fh.read(512)

    if head.startswith(_PDF_MAGIC):
        if file_size > MAX_PDF_BYTES:
            raise DocumentParseError(
                f"PDF file exceeds {MAX_PDF_BYTES} byte limit: {file_size} bytes"
            )
        return "application/pdf"

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        raise DocumentParseError(f"Invalid PDF header in file: {file_path}")

    stripped_head = head.lstrip().lower()
    is_html = suffix in (".html", ".htm") or stripped_head.startswith(_HTML_SNIFF_PREFIXES)
    if is_html:
        if file_size > MAX_HTML_BYTES:
            raise DocumentParseError(
                f"HTML file exceeds {MAX_HTML_BYTES} byte limit: {file_size} bytes"
            )
        return "text/html"

    raise DocumentParseError(f"Unsupported document format: {file_path}")


def _check_raster_pixel_budget(page: pymupdf.Page, dpi: int, page_num: int) -> None:
    rect = page.rect
    scale = float(dpi) / 72.0
    est_pixels = (float(rect.width) * scale) * (float(rect.height) * scale)
    if est_pixels > MAX_RASTER_PIXELS:
        raise DocumentParseError(
            f"Page {page_num} rasterization at {dpi} DPI exceeds pixel limit ({MAX_RASTER_PIXELS})"
        )


def _save_png_atomic(
    image: Image.Image,
    render_png_dir: Path,
    doc_id: str,
    page_num: int,
) -> str:
    target_path = resolve_safe_output_path(render_png_dir, f"{doc_id}_p{page_num}.png")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    atomic_write_bytes(target_path, buf.getvalue())
    return str(target_path)


def _append_word_to_lines(
    lines: list[list[str]],
    current_words: list[str],
    current_key: tuple[int, ...] | None,
    new_key: tuple[int, ...],
    word: str,
) -> tuple[int, ...]:
    if current_key is not None and new_key != current_key:
        lines.append(current_words[:])
        current_words.clear()
    current_words.append(word)
    return new_key


_PDF_TABLE_ERRORS = (PSException, OSError, ValueError)
_PIL_CW_TRANSPOSE: dict[RotationDeg, Image.Transpose] = {
    90: Image.Transpose.ROTATE_270,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_90,
}


def _extract_pdf_tables(file_path: Path, expected_pages: int) -> list[list[list[list[str]]]]:
    per_page_tables: list[list[list[list[str]]]] = [[] for _ in range(expected_pages)]
    try:
        with pdfplumber.open(file_path) as pdf:
            for idx, plumber_page in enumerate(pdf.pages):
                if idx >= expected_pages:
                    break
                try:
                    raw_tables = plumber_page.extract_tables() or []
                except _PDF_TABLE_ERRORS:
                    continue
                cleaned_tables: list[list[list[str]]] = []
                for table in raw_tables:
                    cleaned_rows: list[list[str]] = []
                    for row in table:
                        cleaned_row = [
                            " ".join(str(cell).split()) if cell is not None else "" for cell in row
                        ]
                        if any(cleaned_row):
                            cleaned_rows.append(cleaned_row)
                    if cleaned_rows:
                        cleaned_tables.append(cleaned_rows)
                per_page_tables[idx] = cleaned_tables
    except _PDF_TABLE_ERRORS:
        return [[] for _ in range(expected_pages)]
    return per_page_tables


def _detect_osd_rotation(img: Image.Image) -> RotationDeg:
    try:
        osd = pytesseract.image_to_osd(
            img,
            output_type=pytesseract.Output.DICT,
            timeout=_TESSERACT_TIMEOUT_S,
        )
    except (pytesseract.TesseractError, RuntimeError, OSError, ValueError, TypeError):
        return 0
    raw_rotate = osd.get("rotate", 0)
    try:
        deg = int(raw_rotate)
    except (TypeError, ValueError):
        return 0
    return _normalize_rotation(deg)


def _rotate_pil_cw(img: Image.Image, cw_deg: RotationDeg) -> Image.Image:
    method = _PIL_CW_TRANSPOSE.get(cw_deg)
    return img.transpose(method) if method is not None else img


def _parse_native_pdf_page(
    page: pymupdf.Page,
    page_num: int,
    raw_words: list[tuple[float, float, float, float, str, int, int, int]],
    doc_id: str,
    render_png_dir: Path | None,
) -> tuple[list[PageToken], str, float, float, RotationDeg, str | None]:
    rect = page.rect
    width_pt = float(rect.width)
    height_pt = float(rect.height)
    if width_pt <= 0.0 or height_pt <= 0.0:
        raise DocumentParseError(f"PDF page {page_num} has non-positive dimensions")

    rot_matrix = page.rotation_matrix
    rotation_applied = _normalize_rotation(page.rotation)

    tokens: list[PageToken] = []
    lines: list[list[str]] = []
    current_line_key: tuple[int, ...] | None = None
    current_words: list[str] = []

    sorted_words = sorted(raw_words, key=lambda w: (w[5], w[6], w[7]))
    for wx0, wy0, wx1, wy1, word_text, block_no, line_no, _word_no in sorted_words:
        cleaned = word_text.strip()
        if not cleaned:
            continue
        transformed = pymupdf.Rect(wx0, wy0, wx1, wy1) * rot_matrix
        transformed.normalize()
        bbox = clamp_bbox(
            (transformed.x0 - rect.x0) / width_pt,
            (transformed.y0 - rect.y0) / height_pt,
            (transformed.x1 - rect.x0) / width_pt,
            (transformed.y1 - rect.y0) / height_pt,
        )
        if bbox is None:
            continue

        token_id = make_token_id(page_num, len(tokens))
        tokens.append(PageToken(token_id=token_id, text=cleaned, bbox_norm=bbox))
        current_line_key = _append_word_to_lines(
            lines, current_words, current_line_key, (block_no, line_no), cleaned
        )

    if current_words:
        lines.append(current_words)

    image_path: str | None = None
    if render_png_dir is not None:
        _check_raster_pixel_budget(page, dpi=150, page_num=page_num)
        pix = page.get_pixmap(dpi=150, alpha=False)
        image_path = _save_png_atomic(pix.pil_image(), render_png_dir, doc_id, page_num)

    page_text = "\n".join(" ".join(line) for line in lines)
    return tokens, page_text, width_pt, height_pt, rotation_applied, image_path


def _extract_ocr_tokens(
    ocr_data: dict[str, list[object]],
    page_num: int,
    img_w: int,
    img_h: int,
) -> tuple[list[PageToken], str, float]:
    if img_w <= 0 or img_h <= 0:
        return [], "", 0.0
    texts = ocr_data.get("text", [])
    confs = ocr_data.get("conf", [])
    lefts = ocr_data.get("left", [])
    tops = ocr_data.get("top", [])
    widths = ocr_data.get("width", [])
    heights = ocr_data.get("height", [])
    blocks = ocr_data.get("block_num", [])
    pars = ocr_data.get("par_num", [])
    line_nums = ocr_data.get("line_num", [])

    tokens: list[PageToken] = []
    word_confs: list[float] = []
    lines: list[list[str]] = []
    current_line_key: tuple[int, ...] | None = None
    current_words: list[str] = []

    for i, raw_text in enumerate(texts):
        cleaned = str(raw_text).strip()
        if not cleaned:
            continue
        try:
            conf_val = float(str(confs[i]))
            x_left = float(str(lefts[i]))
            y_top = float(str(tops[i]))
            w_box = float(str(widths[i]))
            h_box = float(str(heights[i]))
            line_key = (int(str(blocks[i])), int(str(pars[i])), int(str(line_nums[i])))
        except (IndexError, TypeError, ValueError):
            continue
        if conf_val < 0.0:
            continue

        bbox = clamp_bbox(
            x_left / float(img_w),
            y_top / float(img_h),
            (x_left + w_box) / float(img_w),
            (y_top + h_box) / float(img_h),
        )
        if bbox is None:
            continue

        token_id = make_token_id(page_num, len(tokens))
        tokens.append(PageToken(token_id=token_id, text=cleaned, bbox_norm=bbox))
        word_confs.append(conf_val)
        current_line_key = _append_word_to_lines(
            lines, current_words, current_line_key, line_key, cleaned
        )

    if current_words:
        lines.append(current_words)

    ocr_confidence = sum(word_confs) / len(word_confs) if word_confs else 0.0
    page_text = "\n".join(" ".join(line) for line in lines)
    return tokens, page_text, ocr_confidence


def _parse_ocr_pdf_page(
    page: pymupdf.Page,
    page_num: int,
    doc_id: str,
    render_png_dir: Path | None,
) -> tuple[list[PageToken], str, float, float, RotationDeg, float, str | None]:
    rect = page.rect
    if float(rect.width) <= 0.0 or float(rect.height) <= 0.0:
        raise DocumentParseError(f"PDF page {page_num} has non-positive dimensions")

    _check_raster_pixel_budget(page, dpi=300, page_num=page_num)
    pix_300 = page.get_pixmap(dpi=300, alpha=False)
    img = pix_300.pil_image()

    osd_rot = _detect_osd_rotation(img)
    upright_img = _rotate_pil_cw(img, osd_rot)

    if osd_rot in (90, 270):
        width_pt = float(rect.height)
        height_pt = float(rect.width)
    else:
        width_pt = float(rect.width)
        height_pt = float(rect.height)

    rotation_applied = _normalize_rotation(page.rotation + osd_rot)

    try:
        ocr_data = pytesseract.image_to_data(
            upright_img,
            output_type=pytesseract.Output.DICT,
            timeout=_TESSERACT_TIMEOUT_S,
        )
    except (pytesseract.TesseractError, RuntimeError, OSError, ValueError, TypeError) as exc:
        raise DocumentParseError(f"OCR failed on page {page_num}: {exc}") from exc

    img_w, img_h = upright_img.size
    tokens, page_text, ocr_confidence = _extract_ocr_tokens(ocr_data, page_num, img_w, img_h)

    image_path: str | None = None
    if render_png_dir is not None:
        target_size = (max(1, round(img_w / 2)), max(1, round(img_h / 2)))
        rendered_150 = upright_img.resize(target_size, Image.Resampling.LANCZOS)
        image_path = _save_png_atomic(rendered_150, render_png_dir, doc_id, page_num)

    return tokens, page_text, width_pt, height_pt, rotation_applied, ocr_confidence, image_path


def _parse_pdf(
    file_path: Path,
    doc_id: str,
    render_png_dir: Path | None,
) -> list[ParsedPage]:
    try:
        pdf_doc = pymupdf.open(file_path)
    except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as exc:
        raise DocumentParseError(f"Failed to open PDF {file_path}: {exc}") from exc

    try:
        page_count = pdf_doc.page_count
        if page_count <= 0:
            raise DocumentParseError(f"PDF contains no pages: {file_path}")
        if page_count > MAX_PDF_PAGES:
            raise DocumentParseError(
                f"PDF page count {page_count} exceeds limit ({MAX_PDF_PAGES}): {file_path}"
            )

        tables_by_page = _extract_pdf_tables(file_path, page_count)
        parsed_pages: list[ParsedPage] = []

        for idx in range(page_count):
            page_num = idx + 1
            try:
                page = pdf_doc[idx]
                raw_words = [
                    (
                        float(w[0]),
                        float(w[1]),
                        float(w[2]),
                        float(w[3]),
                        str(w[4]),
                        int(w[5]),
                        int(w[6]),
                        int(w[7]),
                    )
                    for w in page.get_text("words")
                    if str(w[4]).strip()
                ]
                native_char_count = sum(len(w[4].strip()) for w in raw_words)

                if native_char_count >= _MIN_NATIVE_CHARS:
                    (
                        tokens,
                        page_text,
                        width_pt,
                        height_pt,
                        rotation_applied,
                        image_path,
                    ) = _parse_native_pdf_page(page, page_num, raw_words, doc_id, render_png_dir)
                    ocr_used = False
                    ocr_confidence = None
                else:
                    (
                        tokens,
                        page_text,
                        width_pt,
                        height_pt,
                        rotation_applied,
                        ocr_confidence,
                        image_path,
                    ) = _parse_ocr_pdf_page(page, page_num, doc_id, render_png_dir)
                    ocr_used = True
            except DocumentParseError:
                raise
            except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as exc:
                raise DocumentParseError(
                    f"Failed to parse PDF page {page_num} of {file_path}: {exc}"
                ) from exc

            parsed_pages.append(
                ParsedPage(
                    page_num=page_num,
                    width_pt=width_pt,
                    height_pt=height_pt,
                    rotation_applied=rotation_applied,
                    ocr_used=ocr_used,
                    ocr_confidence=ocr_confidence,
                    text=page_text,
                    tokens=tokens,
                    tables=tables_by_page[idx],
                    tokens_sha256=compute_tokens_sha256(tokens),
                    image_path=image_path,
                    bbox_precision="token",
                )
            )
        return parsed_pages
    finally:
        pdf_doc.close()


def _extract_html_tokens_and_lines(
    soup: BeautifulSoup,
    page_num: int,
) -> tuple[list[PageToken], HtmlPageLayout, str, list[int]]:
    return _html_lines_to_tokens(lines_of_element(soup), page_num)


def _html_lines_to_tokens(
    lines: list[list[str]],
    page_num: int,
) -> tuple[list[PageToken], HtmlPageLayout, str, list[int]]:
    """Turn lines of words into tokens; also return, per word, the token count before it."""
    layout = layout_html_lines(lines)
    tokens: list[PageToken] = []
    word_to_token: list[int] = []
    for placed in layout.words:
        word_to_token.append(len(tokens))
        bbox = clamp_bbox(
            placed.x0 / PAGE_W_PX,
            placed.y0 / PAGE_H_PX,
            placed.x1 / PAGE_W_PX,
            placed.y1 / PAGE_H_PX,
        )
        if bbox is None:
            continue
        token_id = make_token_id(page_num, len(tokens))
        tokens.append(PageToken(token_id=token_id, text=placed.text, bbox_norm=bbox))

    word_to_token.append(len(tokens))
    page_text = "\n".join(" ".join(line) for line in lines)
    return tokens, layout, page_text, word_to_token


_CARRIED_BANNER_TEXT = "Units carried from the table above by SourceTrace"


def _carried_word_ranges(lines: list[list[str]]) -> list[tuple[int, int]]:
    """Word index ranges (start, end) of the carried scale notes among ``lines``."""
    prefix = CARRIED_SCALE_PREFIX.split()
    ranges: list[tuple[int, int]] = []
    offset = 0
    for line in lines:
        if line[: len(prefix)] == prefix:
            ranges.append((offset, offset + len(line)))
        offset += len(line)
    return ranges


def _render_html_png(
    layout: HtmlPageLayout,
    render_png_dir: Path,
    doc_id: str,
    page_num: int,
    carried: list[tuple[int, int]] | None = None,
) -> str:
    """Draw the page. A carried scale note is drawn as a distinct banner, not as page text.

    Its words keep their tokens and boxes (scale verification reads them); only the pixels
    differ, so the page never shows note text that is not part of the document.
    """
    canvas = Image.new("RGB", (PAGE_W_PX, PAGE_H_PX), "white")
    draw = ImageDraw.Draw(canvas)
    font = layout_font(layout.font_px)
    hidden: set[int] = set()
    for start, end in carried or []:
        words = layout.words[start:end]
        if not words:
            continue
        hidden.update(range(start, end))
        top = min(w.y0 for w in words)
        bottom = max(w.y1 for w in words)
        draw.rectangle(
            (MARGIN_X_PX, top, PAGE_W_PX - MARGIN_X_PX, bottom),
            fill=(232, 240, 252),
            outline=(150, 170, 200),
        )
        draw.text((MARGIN_X_PX + 6, top), _CARRIED_BANNER_TEXT, fill=(60, 80, 120), font=font)
    for index, placed in enumerate(layout.words):
        if index in hidden:
            continue
        draw.text((placed.x0, placed.y0), placed.text, fill="black", font=font, anchor="la")
    return _save_png_atomic(canvas, render_png_dir, doc_id, page_num)


def _build_html_page(
    page_num: int,
    tokens: list[PageToken],
    page_text: str,
    tables: list[list[list[str]]],
    image_path: str | None,
    table_layouts: list[TableLayout] | None = None,
) -> ParsedPage:
    return ParsedPage(
        page_num=page_num,
        width_pt=_LETTER_WIDTH_PT,
        height_pt=_LETTER_HEIGHT_PT,
        rotation_applied=0,
        ocr_used=False,
        ocr_confidence=None,
        text=page_text,
        tokens=tokens,
        tables=tables,
        tokens_sha256=compute_tokens_sha256(tokens),
        image_path=image_path,
        table_layouts=table_layouts,
        bbox_precision="token",
    )


def _token_layouts(
    layouts: list[WordLayout | None], word_to_token: list[int]
) -> list[TableLayout] | None:
    """Convert word-offset layouts to token-index layouts; None unless every table has one."""
    last = len(word_to_token) - 1
    out: list[TableLayout] = []

    def at(word: int) -> int:
        return word_to_token[min(max(word, 0), last)]

    for layout in layouts:
        if layout is None:
            return None
        out.append(
            TableLayout(
                start=at(layout.start),
                end=at(layout.end),
                cells=[
                    [(at(s), at(e), col, span) for s, e, col, span in row] for row in layout.cells
                ],
            )
        )
    return out


_STYLE_RE = re.compile(r"\s*([a-z-]+)\s*:\s*([^;]*)", re.IGNORECASE)
_WHITE_RE = re.compile(
    r"^(?:#fff(?:fff)?|white|rgb\(\s*255\s*,\s*255\s*,\s*255\s*\))\b", re.IGNORECASE
)
_ZERO_SIZE_RE = re.compile(r"^0(?:\.0+)?(?:px|pt|em|rem|%|)$", re.IGNORECASE)
_FAR_NEGATIVE_RE = re.compile(r"^-\s*(\d{3,})(?:\.\d+)?(?:px|pt|em|rem|ex|%|in|cm|mm|)$")
_VISUALLY_HIDDEN_CLASS_RE = re.compile(r"hidden|sr-only|visually|offscreen", re.IGNORECASE)
_TINY_FONT_RE = re.compile(r"^(\d*\.?\d+)(px|pt|em|rem)$")
_CLIP_PATH_RE = re.compile(r"^(?:inset\(\s*(?:50|100)%|rect\(\s*0)")
_CLIP_RECT_RE = re.compile(r"^rect\(\s*0\w*[,\s]+0\w*[,\s]+0\w*[,\s]+0")
_SCALE_ZERO_RE = re.compile(
    r"\bscale[xy]?\(\s*0(?:\.0+)?\s*(?:,\s*0(?:\.0+)?\s*)?\)", re.IGNORECASE
)
_HIDDEN_CLASSES = frozenset(
    {"d-none", "hidden", "sr-only", "visually-hidden", "visuallyhidden", "screen-reader-text"}
)
_HIDDEN_TAGS = frozenset({"ix:header", "ix:hidden"})


def _tiny_font(value: str) -> bool:
    found = _TINY_FONT_RE.match(value)
    if found is None:
        return False
    size, unit = float(found.group(1)), found.group(2)
    return size <= (1.0 if unit in ("px", "pt") else 0.1)


def _clipped_away(style: dict[str, str]) -> bool:
    return bool(_CLIP_PATH_RE.match(style.get("clip-path", ""))) or bool(
        _CLIP_RECT_RE.match(style.get("clip", ""))
    )


def _collapsed(style: dict[str, str]) -> bool:
    """A box with no height or no width that cuts off what overflows it."""
    if not style.get("overflow", "").startswith("hidden"):
        return False
    return any(_ZERO_SIZE_RE.match(style.get(k, "x")) for k in ("height", "width"))


def _style_of(tag: Tag) -> dict[str, str]:
    style = tag.attrs.get("style") if tag.attrs else None
    if not isinstance(style, str):
        return {}
    return {k.casefold(): v.strip().casefold() for k, v in _STYLE_RE.findall(style)}


def _has_dark_background(tag: Tag) -> bool:
    """Whether the tag or an ancestor paints a background that is not white."""
    node: Tag | None = tag
    while node is not None and isinstance(node, Tag):
        style = _style_of(node)
        for key in ("background", "background-color"):
            value = style.get(key, "")
            if (
                value
                and not value.startswith(("none", "transparent"))
                and not _WHITE_RE.match(value.split()[0] if value.split() else value)
            ):
                return True
        bgcolor = node.attrs.get("bgcolor") if node.attrs else None
        if isinstance(bgcolor, str) and bgcolor.strip() and not _WHITE_RE.match(bgcolor.strip()):
            return True
        node = node.parent if isinstance(node.parent, Tag) else None
    return False


def _is_hidden(tag: Tag) -> bool:
    """Whether a reader of the page could not see the content of ``tag``."""
    if tag.name in _HIDDEN_TAGS:
        return True
    if not tag.attrs:
        return False
    style = _style_of(tag)
    display = style.get("display", "")
    visibility = style.get("visibility", "")
    hidden_by_style = (
        display.startswith("none")
        or visibility.startswith(("hidden", "collapse"))
        or bool(_ZERO_SIZE_RE.match(style.get("font-size", "x")))
        or _tiny_font(style.get("font-size", ""))
        or style.get("opacity", "") == "0"
        or style.get("color", "").startswith("transparent")
        or style.get("mso-hide", "").startswith("all")
        or bool(_SCALE_ZERO_RE.search(style.get("transform", "")))
        or _clipped_away(style)
        or _collapsed(style)
        or (style.get("max-height", "") == "0" and style.get("overflow", "").startswith("hidden"))
    )
    if not hidden_by_style and style.get("position", "").startswith(("absolute", "fixed")):
        hidden_by_style = any(
            _FAR_NEGATIVE_RE.match(style.get(k, "")) for k in ("left", "top", "right", "bottom")
        )
    if not hidden_by_style and _FAR_NEGATIVE_RE.match(style.get("text-indent", "")):
        hidden_by_style = True
    if not hidden_by_style and _WHITE_RE.match(style.get("color", "")):
        hidden_by_style = not _has_dark_background(tag)
    if not hidden_by_style and tag.name == "font":
        color = str(tag.attrs.get("color", "")).strip()
        if _WHITE_RE.match(color):
            hidden_by_style = not _has_dark_background(tag)
    if not hidden_by_style and _HIDDEN_CLASSES & {
        c.casefold() for c in (tag.attrs.get("class") or [])
    }:
        hidden_by_style = True
    if hidden_by_style or "hidden" in tag.attrs:
        return True
    if str(tag.attrs.get("aria-hidden", "")).casefold() == "true":
        classes = " ".join(tag.attrs.get("class") or [])
        return bool(_VISUALLY_HIDDEN_CLASS_RE.search(classes)) or style.get("clip", "") != ""
    return False


def drop_hidden_content(soup: BeautifulSoup) -> None:
    """Remove what a reader never sees (display:none, hidden attributes, off-screen or white
    text, inline-XBRL header blocks) so that no figure is cited from it."""
    hidden = [tag for tag in soup.find_all(True) if _is_hidden(tag)]
    for tag in hidden:
        if not tag.decomposed:
            tag.decompose()


def _parse_html(
    file_path: Path,
    doc_id: str,
    render_png_dir: Path | None,
    html_page_max_chars: int,
) -> list[ParsedPage]:
    raw_html = file_path.read_text(encoding="utf-8", errors="replace")
    with warnings.catch_warnings():
        # Inline XBRL documents start with an XML declaration but are XHTML; the HTML parser is
        # the right one (it keeps tag names the layout code relies on), so only this warning
        # is silenced and only around parsing.
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(raw_html, "lxml")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    drop_hidden_content(soup)

    sub_pages = split_html_pages(soup, html_page_max_chars)
    if sub_pages is None:
        page_num = 1
        tables, word_layouts = tables_with_layouts(soup)
        tokens, layout, page_text, word_to_token = _extract_html_tokens_and_lines(soup, page_num)
        image_path: str | None = None
        if render_png_dir is not None:
            image_path = _render_html_png(layout, render_png_dir, doc_id, page_num)
        layouts = _token_layouts(word_layouts, word_to_token)
        return [_build_html_page(page_num, tokens, page_text, tables, image_path, layouts)]

    pages: list[ParsedPage] = []
    for page_num, sub in enumerate(sub_pages, start=1):
        tokens, layout, page_text, word_to_token = _html_lines_to_tokens(sub.lines, page_num)
        sub_image: str | None = None
        if render_png_dir is not None:
            sub_image = _render_html_png(
                layout, render_png_dir, doc_id, page_num, _carried_word_ranges(sub.lines)
            )
        pages.append(
            _build_html_page(
                page_num,
                tokens,
                page_text,
                sub.tables,
                sub_image,
                _token_layouts(sub.layouts, word_to_token),
            )
        )
    return pages


def parse_document(
    file_path: Path,
    doc_id: str,
    render_png_dir: Path | None = None,
    cache_dir: Path | None = None,
    html_page_max_chars: int = DEFAULT_HTML_PAGE_MAX_CHARS,
) -> ParsedDocument:
    """Parse a PDF or HTML document into upright pages with token IDs and normalized bboxes.

    HTML longer than ``html_page_max_chars`` of text is split into logical sub-pages (see
    ``core_verify.html_split``); shorter HTML stays a single page.
    """
    validate_doc_id(doc_id)
    mime_type = _detect_mime_type(file_path)

    if mime_type == "application/pdf":
        pages = _parse_pdf(file_path, doc_id, render_png_dir)
    else:
        pages = _parse_html(file_path, doc_id, render_png_dir, html_page_max_chars)

    parsed_doc = ParsedDocument(
        doc_id=doc_id,
        mime_type=mime_type,
        page_count=len(pages),
        pages=pages,
        cache_path=None,
    )

    resolved_cache_dir = cache_dir if cache_dir is not None else default_cache_dir()
    cache_file = write_cached_document(parsed_doc, resolved_cache_dir)
    return parsed_doc.model_copy(update={"cache_path": str(cache_file)})
