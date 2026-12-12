"""Split one long HTML document into bounded logical sub-pages.

HTML has no physical pages, so a long report would otherwise become a single enormous page.
This module walks the DOM into small units (tables, headings, text blocks), packs them into
groups under a character cap, prefers to cut at page-break markers, headings and table
boundaries, and carries the nearest preceding scale declaration ("in millions") into any
sub-page that would otherwise start a table without one. A table too large for one sub-page
is cut by rows; its header rows are repeated on each continuation.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Tag
from bs4.element import NavigableString

from core_verify.period_dates import has_column_labels, has_period_text
from core_verify.scale_text import is_scale_note
from core_verify.table_headers import is_header_row

DEFAULT_HTML_PAGE_MAX_CHARS = 8_000
CARRIED_SCALE_PREFIX = "Carried scale note:"

_BREAK_BEFORE_RE = re.compile(
    r"(?:page-break-before|break-before)\s*:\s*(?:always|page|left|right)", re.IGNORECASE
)
_BREAK_AFTER_RE = re.compile(
    r"(?:page-break-after|break-after)\s*:\s*(?:always|page|left|right)", re.IGNORECASE
)
_HEADING_TEXT_RE = re.compile(r"^(?:item|part|note)\s+\d+[a-z]?\b|^consolidated\b", re.IGNORECASE)
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_MAX_HEADING_CHARS = 160
_MAX_HEADER_ROWS = 5
_MAX_TABLE_NOTE_ROWS = 2
_MAX_SUBPAGES = 1_000
_SOFT_SPLIT_RATIO = 0.5
_LEAD_IN_MAX_CHARS = 300
_CAPTION_END_RE = re.compile(r"[.!?]\s+(?=[A-Z])")
_PERCENT_CAPTION_RE = re.compile(
    r"\bas\s+a\s+percent(?:age)?\b|\bpercent(?:age)?\s+of\b|\bin\s+percent\b|%\s+of\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class WordLayout:
    """Table geometry in word offsets, before words are turned into tokens.

    Offsets are relative to the start of the owning unit, then to the sub-page. Each cell is
    ``(first_word, end_word, column, column_span)``; column is -1 when row spans make the
    grid untrustworthy.
    """

    start: int
    end: int
    cells: list[list[tuple[int, int, int, int]]]

    def shifted(self, delta: int) -> "WordLayout":
        return WordLayout(
            self.start + delta,
            self.end + delta,
            [[(s + delta, e + delta, c, n) for s, e, c, n in row] for row in self.cells],
        )


@dataclass(slots=True)
class HtmlSubPage:
    """Text lines and tables of one logical sub-page."""

    lines: list[list[str]]
    tables: list[list[list[str]]]
    layouts: list[WordLayout | None] = field(default_factory=list)


@dataclass(slots=True)
class _Unit:
    lines: list[list[str]]
    tables: list[list[list[str]]] = field(default_factory=list)
    layouts: list[WordLayout | None] = field(default_factory=list)
    is_table: bool = False
    heading: bool = False
    boundary: bool = False
    row_atoms: list["_Unit"] | None = None

    @property
    def chars(self) -> int:
        return sum(sum(len(w) + 1 for w in line) for line in self.lines)

    @property
    def words(self) -> int:
        return sum(len(line) for line in self.lines)

    def note_lines(self) -> list[list[str]]:
        """Lines that may declare a scale for what follows.

        A text unit offers every line. A table offers only its leading header rows, so a row
        label such as "Shares (in thousands)" deeper in the table is never a declaration.
        """
        if not self.is_table:
            return self.lines
        rows: list[list[str]] = []
        for row in self.tables[0][:_MAX_TABLE_NOTE_ROWS] if self.tables else []:
            if not is_header_row(row):
                break
            rows.append(" ".join(row).split())
        return rows

    def scale_line(self) -> list[str] | None:
        """The declaration closest to what follows this unit, or None."""
        found = [line for line in self.note_lines() if is_scale_note(" ".join(line))]
        return found[-1] if found else None

    def has_scale(self) -> bool:
        return self.scale_line() is not None


class TextLine(list[str]):
    """One visual line of words; ``starts`` holds the word indexes where a new table cell begins."""

    __slots__ = ("starts",)

    def __init__(self, words: Iterable[str] = (), starts: Iterable[int] = ()) -> None:
        super().__init__(words)
        self.starts: frozenset[int] = frozenset(starts)


def _lines_of(text: str) -> list[list[str]]:
    return [words for raw in text.splitlines() if (words := raw.split())]


def lines_of_element(root: Tag) -> list[list[str]]:
    """Text lines of ``root`` in document order, with one line per table row.

    Text outside tables gets one line per string. Consecutive strings of the same table row
    share a line and remember where each cell starts, so the cells of a row stay together
    instead of each landing on its own line. Words and their order are exactly those of
    ``root.get_text()`` split on whitespace.
    """
    out: list[list[str]] = []
    row: list[str] = []
    starts: list[int] = []
    row_key: int | None = None
    cell_key: int | None = None

    def flush() -> None:
        nonlocal row, starts, row_key, cell_key
        if row:
            out.append(TextLine(row, starts))
        row, starts, row_key, cell_key = [], [], None, None

    for string in root.strings:
        text_lines = _lines_of(str(string))
        if not text_lines:
            continue
        tr: Tag | None = None
        cell: Tag | None = None
        for parent in string.parents:
            if cell is None and parent.name in ("td", "th"):
                cell = parent
            if parent.name == "tr":
                tr = parent
                break
            if parent is root:
                break
        if tr is None:
            flush()
            out.extend(TextLine(words) for words in text_lines)
            continue
        if id(tr) != row_key:
            flush()
            row_key = id(tr)
        if row and id(cell) != cell_key:
            starts.append(len(row))
        cell_key = id(cell)
        row.extend(word for words in text_lines for word in words)
    flush()
    return out


def _int_attr(cell: Tag, name: str) -> int:
    raw = cell.get(name)
    value = raw[0] if isinstance(raw, list) and raw else raw
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return 1
    return number if 1 <= number <= 1_000 else 1


def _rows_of(table_el: Tag) -> list[tuple[list[str], list[Tag]]]:
    """Non-empty rows of one table (not of nested tables) as cell texts plus cell elements."""
    rows: list[tuple[list[str], list[Tag]]] = []
    for tr in table_el.find_all("tr"):
        if not isinstance(tr, Tag) or tr.find_parent("table") is not table_el:
            continue
        cells = [
            cell
            for cell in tr.find_all(["th", "td"])
            if isinstance(cell, Tag) and cell.find_parent("table") is table_el
        ]
        texts = [" ".join(cell.get_text(" ", strip=True).split()) for cell in cells]
        if any(texts):
            rows.append((texts, cells))
    return rows


def word_spans(root: Tag) -> dict[int, tuple[int, int]]:
    """Word ranges (relative to ``root``) covered by every table, row and cell element.

    The words are those of ``root.get_text()`` split on whitespace, which is exactly how the
    parser turns text into tokens, so a range maps straight onto token positions.
    """
    spans: dict[int, list[int]] = {}
    count = 0
    for string in root.strings:
        n = len(string.split())
        if not n:
            continue
        for parent in string.parents:
            if parent.name in ("td", "th", "table", "tr"):
                key = id(parent)
                if key in spans:
                    spans[key][1] = count + n
                else:
                    spans[key] = [count, count + n]
            if parent is root:
                break
        count += n
    return {key: (start, end) for key, (start, end) in spans.items()}


def _layout_of(
    table_el: Tag,
    rows: list[tuple[list[str], list[Tag]]],
    spans: dict[int, tuple[int, int]],
    *,
    row_spans: bool,
) -> WordLayout:
    cells_out: list[list[tuple[int, int, int, int]]] = []
    for _texts, cells in rows:
        col = 0
        row_cells: list[tuple[int, int, int, int]] = []
        previous_end = 0
        for cell in cells:
            span = spans.get(id(cell))
            start, end = span if span is not None else (previous_end, previous_end)
            width = _int_attr(cell, "colspan")
            row_cells.append((start, end, -1 if row_spans else col, width))
            col += width
            previous_end = end
        cells_out.append(row_cells)
    table_span = spans.get(id(table_el), (0, 0))
    return WordLayout(table_span[0], table_span[1], cells_out)


def _has_row_spans(table_el: Tag) -> bool:
    return any(
        _int_attr(cell, "rowspan") > 1
        for cell in table_el.find_all(["td", "th"])
        if isinstance(cell, Tag)
    )


def tables_with_layouts(root: Tag) -> tuple[list[list[list[str]]], list[WordLayout | None]]:
    """Tables under ``root`` (outer first, then nested) and their word-level layouts."""
    spans = word_spans(root)
    tables: list[list[list[str]]] = []
    layouts: list[WordLayout | None] = []
    elements = [root] if root.name == "table" else []
    elements.extend(el for el in root.find_all("table") if isinstance(el, Tag))
    for el in elements:
        rows = _rows_of(el)
        if not rows:
            continue
        tables.append([texts for texts, _cells in rows])
        layouts.append(_layout_of(el, rows, spans, row_spans=_has_row_spans(el)))
    return tables, layouts


def _style(el: Tag) -> str:
    value = el.get("style")
    return value if isinstance(value, str) else ""


def _is_heading(el: Tag, text: str) -> bool:
    if el.name in _HEADING_TAGS:
        return True
    return len(text) <= _MAX_HEADING_CHARS and bool(_HEADING_TEXT_RE.match(text))


def _row_atoms(table_el: Tag) -> list[_Unit]:
    atoms: list[_Unit] = []
    row_spans = _has_row_spans(table_el)
    for tr in table_el.find_all("tr"):
        if not isinstance(tr, Tag) or tr.find_parent("table") is not table_el:
            continue
        cells = [
            cell
            for cell in tr.find_all(["th", "td"])
            if isinstance(cell, Tag) and cell.find_parent("table") is table_el
        ]
        row = [" ".join(cell.get_text(" ", strip=True).split()) for cell in cells]
        if not any(row):
            continue
        lines = lines_of_element(tr)
        layout = _layout_of(tr, [(row, cells)], word_spans(tr), row_spans=row_spans)
        atoms.append(_Unit(lines=lines, tables=[[row]], layouts=[layout], is_table=True))
    return atoms


@dataclass(slots=True)
class _NodeFlags:
    has_table: bool = False
    has_break: bool = False
    has_hr: bool = False
    text_chars: int = 0


def _node_flags(root: Tag) -> dict[int, _NodeFlags]:
    """Structural flags of every element under ``root``, computed in one linear pass."""
    flags: dict[int, _NodeFlags] = {}
    for el in reversed(list(root.descendants)):
        if isinstance(el, NavigableString):
            parent = el.parent
            if parent is not None and type(el) is NavigableString:
                own = flags.setdefault(id(parent), _NodeFlags())
                own.text_chars += sum(len(w) + 1 for w in el.split())
            continue
        if not isinstance(el, Tag):
            continue
        node = flags.setdefault(id(el), _NodeFlags())
        style = _style(el)
        if el.name == "table":
            node.has_table = True
        if el.name == "hr":
            node.has_hr = True
        if _BREAK_BEFORE_RE.search(style) or _BREAK_AFTER_RE.search(style):
            node.has_break = True
        parent_el = el.parent
        if isinstance(parent_el, Tag):
            up = flags.setdefault(id(parent_el), _NodeFlags())
            up.has_table = up.has_table or node.has_table
            up.has_break = up.has_break or node.has_break
            up.has_hr = up.has_hr or node.has_hr
            up.text_chars += node.text_chars
    return flags


def _walk(
    node: Tag,
    out: list[_Unit],
    state: dict[str, bool],
    max_chars: int,
    flags: dict[int, _NodeFlags],
) -> None:
    for child in node.children:
        if isinstance(child, NavigableString):
            lines = _lines_of(str(child)) if type(child) is NavigableString else []
            if lines:
                out.append(_Unit(lines=lines, boundary=state["pending"]))
                state["pending"] = False
            continue
        if not isinstance(child, Tag):
            continue
        style = _style(child)
        if child.name == "hr" or _BREAK_BEFORE_RE.search(style):
            state["pending"] = True
        if child.name == "table":
            lines = lines_of_element(child)
            if lines:
                tables, layouts = tables_with_layouts(child)
                unit = _Unit(
                    lines=lines,
                    tables=tables,
                    layouts=layouts,
                    is_table=True,
                    boundary=state["pending"],
                )
                if unit.chars > max_chars:
                    unit.row_atoms = _row_atoms(child)
                out.append(unit)
                state["pending"] = False
        else:
            info = flags.get(id(child), _NodeFlags())
            structural = (
                info.has_table or info.has_break or info.has_hr or info.text_chars > max_chars
            )
            if structural and child.name not in _HEADING_TAGS:
                _walk(child, out, state, max_chars, flags)
            else:
                text = " ".join(child.get_text(" ", strip=True).split())
                if text:
                    out.append(
                        _Unit(
                            lines=lines_of_element(child),
                            heading=_is_heading(child, text),
                            boundary=state["pending"],
                        )
                    )
                    state["pending"] = False
        if _BREAK_AFTER_RE.search(style):
            state["pending"] = True


def _split_oversized(unit: _Unit, max_chars: int) -> list[_Unit]:
    """Cut a unit larger than ``max_chars`` into pieces, by table rows or by text lines."""
    if unit.chars <= max_chars:
        return [unit]
    if unit.is_table and unit.row_atoms:
        atoms = unit.row_atoms
        header: list[_Unit] = []
        for atom in atoms[:_MAX_HEADER_ROWS]:
            if not is_header_row(atom.tables[0][0]):
                break
            header.append(atom)
        while header and sum(a.chars for a in header) > max_chars // 2:
            header.pop()
        body = atoms[len(header) :]
        budget = max(1, max_chars - sum(a.chars for a in header))
        chunks: list[list[_Unit]] = []
        starts: list[int] = []
        current: list[_Unit] = []
        size = 0
        for position, atom in enumerate(body):
            if current and size + atom.chars > budget:
                chunks.append(current)
                current, size = [], 0
            if not current:
                starts.append(position)
            current.append(atom)
            size += atom.chars
        if current:
            chunks.append(current)
        table_pieces = [
            _table_piece(_piece_header(header, body, start), chunk)
            for start, chunk in zip(starts or [0], chunks or [[]], strict=True)
        ]
        table_pieces[0].boundary = unit.boundary
        return table_pieces
    pieces: list[_Unit] = []
    chunk: list[list[str]] = []
    size = 0
    for line in unit.lines:
        line_chars = sum(len(w) + 1 for w in line)
        if chunk and size + line_chars > max_chars:
            pieces.append(_Unit(lines=chunk, is_table=unit.is_table))
            chunk, size = [], 0
        chunk.append(line)
        size += line_chars
    if chunk:
        pieces.append(_Unit(lines=chunk, is_table=unit.is_table))
    if pieces:
        pieces[0].boundary = unit.boundary
        pieces[0].heading = unit.heading
        if unit.is_table:
            pieces[0].tables = unit.tables
            # Words were cut across pieces, so cell geometry no longer applies.
            pieces[0].layouts = [None for _ in unit.tables]
    return pieces


def _piece_header(header: list[_Unit], body: list[_Unit], start: int) -> list[_Unit]:
    """Header rows a piece starting at ``body[start]`` repeats.

    Besides the table's leading header, a piece repeats the last period rows above it: a
    stacked "Three Months Ended ..." row is added to the header, and a whole header block
    (period and column labels) that restarts the table further down replaces it, so that no
    row is read under the period of a block it does not belong to.
    """
    run: tuple[int, int] | None = None
    first: int | None = None
    for position in range(start + 1):
        row = body[position].tables[0][0] if position < start else None
        if row is not None and is_header_row(row) and any(cell.strip() for cell in row):
            first = position if first is None else first
        elif first is not None:
            if has_period_text([a.tables[0][0] for a in body[first:position]]):
                run = (first, position)
            first = None
    if run is None:
        return header
    carried = body[run[0] : run[1]]
    if has_column_labels([a.tables[0][0] for a in carried]):
        notes = [a for a in header if is_scale_note(" ".join(a.tables[0][0]))]
        return [*notes, *carried]
    return [*header, *carried]


def _table_piece(header: list[_Unit], body: list[_Unit]) -> _Unit:
    """Build a table piece that repeats the header rows before its own rows."""
    atoms = [*header, *body]
    rows = [row for atom in atoms for row in atom.tables[0]]
    cells: list[list[tuple[int, int, int, int]]] = []
    offset = 0
    for atom in atoms:
        layout = atom.layouts[0]
        if layout is not None:
            cells.extend(layout.shifted(offset).cells)
        offset += atom.words
    layout_out = WordLayout(0, offset, cells) if rows and len(cells) == len(rows) else None
    return _Unit(
        lines=[line for atom in atoms for line in atom.lines],
        tables=[rows] if rows else [],
        layouts=[layout_out] if rows else [],
        is_table=True,
    )


def _is_lead_in(unit: _Unit) -> bool:
    return (
        not unit.is_table
        and unit.chars <= _LEAD_IN_MAX_CHARS
        and (unit.heading or unit.has_scale())
    )


def _pack(units: list[_Unit], max_chars: int) -> list[list[_Unit]]:
    groups: list[list[_Unit]] = []
    current: list[_Unit] = []
    size = 0
    for unit in units:
        if current and size + unit.chars > max_chars:
            carry: list[_Unit] = []
            while current and _is_lead_in(current[-1]) and len(current) > 1:
                carry.insert(0, current.pop())
            groups.append(current)
            current = carry
            size = sum(u.chars for u in current)
        elif current and (unit.boundary or unit.heading) and size >= max_chars * _SOFT_SPLIT_RATIO:
            groups.append(current)
            current, size = [], 0
        current.append(unit)
        size += unit.chars
    if current:
        groups.append(current)
    return groups


def _is_percent_table(unit: "_Unit", caption: list[str]) -> bool:
    """A table of shares ("%" cells, or introduced "as a percentage of ...") has no amount scale."""
    if any("%" in cell for table in unit.tables for row in table for cell in row):
        return True
    text = " ".join(caption)
    ends = list(_CAPTION_END_RE.finditer(text))
    return bool(_PERCENT_CAPTION_RE.search(text[ends[-1].end() :] if ends else text))


def _with_carried_scale(groups: list[list[_Unit]]) -> list[HtmlSubPage]:
    """Assemble sub-pages, carrying the nearest preceding scale note to ungoverned tables.

    Notes come only from text units and a table's own header rows. A table with no note
    between the previous table (or the sub-page start) and itself gets the nearest preceding
    note inserted right before it, behind a fixed prefix so it stays recognizable as carried.
    """
    pages: list[HtmlSubPage] = []
    nearest: list[str] | None = None
    for group in groups:
        lines: list[list[str]] = []
        tables: list[list[list[str]]] = []
        layouts: list[WordLayout | None] = []
        words = 0
        governed = False
        caption: list[str] = []
        for unit in group:
            own = unit.scale_line()
            if unit.is_table:
                if (
                    own is None
                    and not governed
                    and nearest is not None
                    and not _is_percent_table(unit, caption)
                ):
                    carried = [*CARRIED_SCALE_PREFIX.split(), *nearest]
                    lines.append(carried)
                    words += len(carried)
                for layout in unit.layouts:
                    layouts.append(layout.shifted(words) if layout is not None else None)
                tables.extend(unit.tables)
                governed = False
                caption = []
            else:
                caption = [*caption, *(word for line in unit.lines for word in line)][-60:]
                if own is not None:
                    governed = True
            if own is not None:
                nearest = own
            lines.extend(unit.lines)
            words += unit.words
        pages.append(HtmlSubPage(lines=lines, tables=tables, layouts=layouts))
    return pages


def split_html_pages(soup: BeautifulSoup, max_chars: int) -> list[HtmlSubPage] | None:
    """Split ``soup`` into sub-pages, or return None when the whole document fits one page."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if len(soup.get_text("\n")) <= max_chars:
        return None
    root = soup.body if isinstance(soup.body, Tag) else soup
    units: list[_Unit] = []
    flags = _node_flags(root)
    cap = max_chars
    while True:
        units = []
        _walk(root, units, {"pending": False}, cap, flags)
        flat = [piece for unit in units for piece in _split_oversized(unit, cap)]
        if not flat:
            return None
        groups = _pack(flat, cap)
        if len(groups) <= _MAX_SUBPAGES:
            break
        cap *= 2
    if len(groups) <= 1:
        return None
    return _with_carried_scale(groups)
