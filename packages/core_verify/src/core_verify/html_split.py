"""Split one long HTML document into bounded logical sub-pages.

HTML has no physical pages, so a long report would otherwise become a single enormous page.
This module walks the DOM into small units (tables, headings, text blocks), packs them into
groups under a character cap, prefers to cut at page-break markers, headings and table
boundaries, and carries the nearest preceding scale declaration ("in millions") into any
sub-page that would otherwise start a table without one. A table too large for one sub-page
is cut by rows; its header rows are repeated on each continuation.
"""

import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Tag
from bs4.element import NavigableString

DEFAULT_HTML_PAGE_MAX_CHARS = 8_000

_SCALE_RE = re.compile(
    r"\bin\s+(?:thousands|millions|billions)\b|\(\s*(?:in\s+)?000s?\s*\)|['\u2019$]000s?\b",
    re.IGNORECASE,
)
_BREAK_BEFORE_RE = re.compile(
    r"(?:page-break-before|break-before)\s*:\s*(?:always|page|left|right)", re.IGNORECASE
)
_BREAK_AFTER_RE = re.compile(
    r"(?:page-break-after|break-after)\s*:\s*(?:always|page|left|right)", re.IGNORECASE
)
_HEADING_TEXT_RE = re.compile(r"^(?:item|part|note)\s+\d+[a-z]?\b|^consolidated\b", re.IGNORECASE)
_NUMERIC_CELL_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_MAX_HEADING_CHARS = 160
_MAX_NOTE_CHARS = 240
_MAX_HEADER_ROWS = 3
_SOFT_SPLIT_RATIO = 0.5
_LEAD_IN_MAX_CHARS = 300


@dataclass(slots=True)
class HtmlSubPage:
    """Text lines and tables of one logical sub-page."""

    lines: list[list[str]]
    tables: list[list[list[str]]]


@dataclass(slots=True)
class _Unit:
    lines: list[list[str]]
    tables: list[list[list[str]]] = field(default_factory=list)
    is_table: bool = False
    heading: bool = False
    boundary: bool = False
    row_atoms: list["_Unit"] | None = None

    @property
    def chars(self) -> int:
        return sum(sum(len(w) + 1 for w in line) for line in self.lines)

    def scale_line(self) -> list[str] | None:
        found = [
            line
            for line in self.lines
            if _SCALE_RE.search(" ".join(line)) and len(" ".join(line)) <= _MAX_NOTE_CHARS
        ]
        return min(found, key=len) if found else None

    def has_scale(self) -> bool:
        return any(_SCALE_RE.search(" ".join(line)) for line in self.lines)


def _lines_of(text: str) -> list[list[str]]:
    return [words for raw in text.splitlines() if (words := raw.split())]


def _clean_rows(table_el: Tag) -> list[list[str]]:
    rows: list[list[str]] = []
    for tr in table_el.find_all("tr"):
        if not isinstance(tr, Tag) or tr.find_parent("table") is not table_el:
            continue
        cells = [
            cell
            for cell in tr.find_all(["th", "td"])
            if isinstance(cell, Tag) and cell.find_parent("table") is table_el
        ]
        row = [" ".join(cell.get_text(" ", strip=True).split()) for cell in cells]
        if any(row):
            rows.append(row)
    return rows


def _all_tables(table_el: Tag) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    for el in [table_el, *table_el.find_all("table")]:
        if isinstance(el, Tag):
            rows = _clean_rows(el)
            if rows:
                tables.append(rows)
    return tables


def _style(el: Tag) -> str:
    value = el.get("style")
    return value if isinstance(value, str) else ""


def _is_heading(el: Tag, text: str) -> bool:
    if el.name in _HEADING_TAGS:
        return True
    return len(text) <= _MAX_HEADING_CHARS and bool(_HEADING_TEXT_RE.match(text))


def _row_atoms(table_el: Tag) -> list[_Unit]:
    atoms: list[_Unit] = []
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
        atoms.append(_Unit(lines=_lines_of(tr.get_text("\n")), tables=[[row]], is_table=True))
    return atoms


def _walk(node: Tag, out: list[_Unit], state: dict[str, bool], max_chars: int) -> None:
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
            lines = _lines_of(child.get_text("\n"))
            if lines:
                unit = _Unit(
                    lines=lines,
                    tables=_all_tables(child),
                    is_table=True,
                    boundary=state["pending"],
                )
                if unit.chars > max_chars:
                    unit.row_atoms = _row_atoms(child)
                out.append(unit)
                state["pending"] = False
        else:
            text = " ".join(child.get_text(" ", strip=True).split())
            structural = (
                child.find("table") is not None
                or _BREAK_BEFORE_RE.search(str(child)) is not None
                or _BREAK_AFTER_RE.search(str(child)) is not None
                or child.find("hr") is not None
                or len(text) > max_chars
            )
            if structural and child.name not in _HEADING_TAGS:
                _walk(child, out, state, max_chars)
            elif text:
                out.append(
                    _Unit(
                        lines=_lines_of(child.get_text("\n")),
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
            if _NUMERIC_CELL_RE.search(" ".join(atom.tables[0][0])):
                break
            header.append(atom)
        body = atoms[len(header) :]
        budget = max(1, max_chars - sum(a.chars for a in header))
        chunks: list[list[_Unit]] = []
        current: list[_Unit] = []
        size = 0
        for atom in body:
            if current and size + atom.chars > budget:
                chunks.append(current)
                current, size = [], 0
            current.append(atom)
            size += atom.chars
        if current:
            chunks.append(current)
        table_pieces = [_table_piece(header, chunk) for chunk in chunks or [[]]]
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
    return pieces


def _table_piece(header: list[_Unit], body: list[_Unit]) -> _Unit:
    """Build a table piece that repeats the header rows before its own rows."""
    atoms = [*header, *body]
    rows = [row for atom in atoms for row in atom.tables[0]]
    return _Unit(
        lines=[line for atom in atoms for line in atom.lines],
        tables=[rows] if rows else [],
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


def _with_carried_scale(groups: list[list[_Unit]]) -> list[HtmlSubPage]:
    pages: list[HtmlSubPage] = []
    carried: list[str] | None = None
    for group in groups:
        first_table = next((i for i, u in enumerate(group) if u.is_table), None)
        governed = group[: (first_table + 1) if first_table is not None else len(group)]
        lines: list[list[str]] = []
        for index, unit in enumerate(group):
            if (
                index == first_table
                and carried is not None
                and not any(u.has_scale() for u in governed)
            ):
                lines.append(carried)
            lines.extend(unit.lines)
        for unit in group:
            note = unit.scale_line()
            if note is not None:
                carried = note
        pages.append(HtmlSubPage(lines=lines, tables=[t for unit in group for t in unit.tables]))
    return pages


def split_html_pages(soup: BeautifulSoup, max_chars: int) -> list[HtmlSubPage] | None:
    """Split ``soup`` into sub-pages, or return None when the whole document fits one page."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if len(soup.get_text("\n")) <= max_chars:
        return None
    root = soup.body if isinstance(soup.body, Tag) else soup
    units: list[_Unit] = []
    _walk(root, units, {"pending": False}, max_chars)
    flat = [piece for unit in units for piece in _split_oversized(unit, max_chars)]
    if not flat:
        return None
    groups = _pack(flat, max_chars)
    if len(groups) <= 1:
        return None
    return _with_carried_scale(groups)
