"""Deterministic page geometry for HTML text.

HTML has no pages, so the parser lays its words out on a virtual Letter page. The same layout
produces the token boxes and the rendered PNG: every word is measured with one bundled font
and drawn exactly where its box says, so a token box lies on the glyphs of that word. Table
cells of one row stay on one line, separated by a wider gap than words inside a cell.
"""

import math
from dataclasses import dataclass
from functools import cache
from io import BytesIO

from PIL import ImageFont
from PIL.ImageFont import FreeTypeFont

PAGE_W_PX = 1275
PAGE_H_PX = 1650
MARGIN_X_PX = 26
MARGIN_Y_PX = 33
FONT_SIZES = (12, 11, 10, 9, 8, 7, 6)
_ROW_LEADING_PX = 2
_CELL_GAP_SPACES = 3


@dataclass(frozen=True, slots=True)
class PlacedWord:
    """A word and its pixel box (x0, y0, x1, y1) on the virtual page."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True, slots=True)
class HtmlPageLayout:
    """Placed words of one page, in token order, plus the font size they are drawn with."""

    font_px: int
    words: list[PlacedWord]


@cache
def layout_font(size: int) -> FreeTypeFont:
    """The TrueType font bundled with Pillow at ``size`` pixels (identical on every host).

    The basic layout engine is requested explicitly: hosts with Raqm would otherwise shape
    text with it and measure words slightly differently from hosts without it.
    """
    bundled = ImageFont.load_default(size=size)
    if not isinstance(bundled, FreeTypeFont):
        raise RuntimeError("Pillow was built without FreeType; HTML layout needs it")
    source = bundled.path
    if not isinstance(source, BytesIO):
        raise RuntimeError("Pillow's bundled font is no longer an in-memory file")
    source.seek(0)
    return ImageFont.truetype(BytesIO(source.read()), size, layout_engine=ImageFont.Layout.BASIC)


class _Measure:
    def __init__(self, size: int) -> None:
        self.size = size
        self.font = layout_font(size)
        self.space = max(2, round(self.font.getlength(" ")))
        self.cell_gap = self.space * _CELL_GAP_SPACES
        ascent, descent = self.font.getmetrics()
        self.glyph_h = ascent + descent
        self.pitch = self.glyph_h + _ROW_LEADING_PX
        self._widths: dict[str, int] = {}

    def width(self, word: str) -> int:
        cached = self._widths.get(word)
        if cached is None:
            cached = max(1, math.ceil(self.font.getlength(word)))
            self._widths[word] = cached
        return cached


def _flow(lines: list[list[str]], measure: _Measure) -> tuple[list[tuple[str, int, int]], int]:
    """Place words left to right, wrapping at the right margin; return (word, x, row) and rows."""
    right = PAGE_W_PX - MARGIN_X_PX
    placed: list[tuple[str, int, int]] = []
    row = -1
    for line in lines:
        starts: frozenset[int] = getattr(line, "starts", frozenset())
        row += 1
        x = MARGIN_X_PX
        for index, word in enumerate(line):
            w = measure.width(word)
            if index > 0:
                x += measure.cell_gap if index in starts else measure.space
            if x + w > right and x > MARGIN_X_PX:
                row += 1
                x = MARGIN_X_PX
            placed.append((word, x, row))
            x += w
    return placed, row + 1


def layout_html_lines(lines: list[list[str]]) -> HtmlPageLayout:
    """Lay out lines of words on the page, with the largest font that fits them all."""
    usable_h = PAGE_H_PX - 2 * MARGIN_Y_PX
    chosen: _Measure | None = None
    placed: list[tuple[str, int, int]] = []
    rows = 0
    for size in FONT_SIZES:
        measure = _Measure(size)
        placed, rows = _flow(lines, measure)
        chosen = measure
        if rows * measure.pitch <= usable_h:
            break
    assert chosen is not None
    pitch = float(chosen.pitch)
    glyph_h = float(chosen.glyph_h)
    if rows * pitch > usable_h:
        pitch = usable_h / float(max(1, rows))
        glyph_h = min(glyph_h, pitch)
    words = [
        PlacedWord(
            text=word,
            x0=float(x),
            y0=MARGIN_Y_PX + row * pitch,
            x1=float(min(x + chosen.width(word), PAGE_W_PX)),
            y1=MARGIN_Y_PX + row * pitch + glyph_h,
        )
        for word, x, row in placed
    ]
    return HtmlPageLayout(font_px=chosen.size, words=words)
