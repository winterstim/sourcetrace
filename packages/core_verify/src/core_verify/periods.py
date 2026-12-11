"""Period guard: a cited table cell must sit in the column of the most recent period.

Financial tables list several fiscal periods side by side, and a model can cite the prior-year
cell with a perfectly matching number. Using the token geometry recorded at parse time, a
cited cell is mapped to its column header and rejected unless that column is the most
recent period of the table. Pages without recorded geometry (PDF) are not judged.
"""

import re
from collections.abc import Collection

from core_verify.models import (
    FieldCandidate,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    RejectedField,
    TableLayout,
)
from core_verify.table_headers import YEAR_RE, is_header_row

_MAX_HEADER_ROWS = 8
_QUARTER_RE = re.compile(
    r"\b(?:three|3|thirteen|13)\s+(?:months?|weeks?)\b|\bquarters?\b|\bquarterly\b",
    re.IGNORECASE,
)
_ANNUAL_RE = re.compile(
    r"\b(?:year|years|twelve\s+months|12\s+months|fiscal\s+year|52\s+weeks|53\s+weeks)\b",
    re.IGNORECASE,
)

_Cell = tuple[int, int, int, int]


def _locate(page: ParsedPage, token_indexes: list[int]) -> tuple[int, int, int] | None:
    """Find (table, row, cell) holding the first cited token that contains a digit."""
    layouts = page.table_layouts
    if layouts is None or len(layouts) != len(page.tables):
        return None
    numeric = [i for i in token_indexes if any(ch.isdigit() for ch in page.tokens[i].text)]
    if not numeric:
        return None
    target = numeric[0]
    best: tuple[int, int, int] | None = None
    best_width: int | None = None
    for t, layout in enumerate(layouts):
        if not layout.start <= target < layout.end or len(layout.cells) != len(page.tables[t]):
            continue
        width = layout.end - layout.start
        if best_width is not None and width >= best_width:
            continue
        for r, row in enumerate(layout.cells):
            for c, (lo, hi, _col, _span) in enumerate(row):
                if lo <= target < hi:
                    best, best_width = (t, r, c), width
    return best


def _has_digit(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def _covering(row: list[_Cell], col: int) -> list[int]:
    return [i for i, (_lo, _hi, c, span) in enumerate(row) if c >= 0 and c <= col < c + span]


def _period_problem(
    table: list[list[str]], layout: TableLayout, row_i: int, cell_i: int
) -> str | None:
    """Return a mismatch description for the cited cell, or None when it is acceptable."""
    header_rows = 0
    while (
        header_rows < min(row_i, _MAX_HEADER_ROWS)
        and header_rows < len(table)
        and is_header_row(table[header_rows])
    ):
        header_rows += 1
    if row_i < header_rows or row_i >= len(table):
        return None
    data = table[row_i]
    value_cells = [i for i, text in enumerate(data) if i > 0 and _has_digit(text)]
    if cell_i not in value_cells:
        return None
    ordinal = value_cells.index(cell_i)

    # The header row that names the most periods, the last one on ties.
    year_row = -1
    most = 0
    for h in range(header_rows):
        count = sum(1 for i, text in enumerate(table[h]) if i > 0 and YEAR_RE.search(text))
        if count and count >= most:
            year_row, most = h, count
    cited_cell = layout.cells[row_i][cell_i]
    header_text = " ".join(" ".join(table[h]) for h in range(header_rows))

    if year_row < 0:
        return (
            None
            if ordinal == 0
            else "no period header and the cited cell is not the first value column"
        )

    year_cells = [i for i, text in enumerate(table[year_row]) if i > 0 and YEAR_RE.search(text)]

    def year_of(i: int) -> int:
        return max(int(m) for m in YEAR_RE.findall(table[year_row][i]))

    latest = max(year_of(i) for i in year_cells)
    cited_year: int | None = None
    if len(year_cells) == len(value_cells):
        cited_year = year_of(year_cells[ordinal])
    elif cited_cell[2] >= 0:
        covering = [i for i in _covering(layout.cells[year_row], cited_cell[2]) if i in year_cells]
        if len(covering) == 1:
            cited_year = year_of(covering[0])
    if cited_year is None:
        return "the period of the cited column cannot be determined"
    if cited_year != latest:
        return f"cited column is {cited_year}, most recent period is {latest}"

    if _QUARTER_RE.search(header_text) and _ANNUAL_RE.search(header_text):
        if cited_cell[2] < 0:
            return "table mixes quarterly and annual columns and the column cannot be located"
        labels = [
            table[h][i]
            for h in range(header_rows)
            for i in _covering(layout.cells[h], cited_cell[2])
        ]
        label_text = " ".join(labels)
        if _QUARTER_RE.search(label_text) and not _ANNUAL_RE.search(label_text):
            return "cited column is quarterly while the table has an annual column"
    return None


def apply_period_guard(
    parsed_doc: ParsedDocument,
    candidates: list[FieldCandidate],
    period_field_paths: Collection[str],
) -> tuple[list[FieldCandidate], list[RejectedField]]:
    """Reject candidates whose cited cell is not in the most recent period column."""
    paths = set(period_field_paths)
    if not paths:
        return list(candidates), []
    pages = {page.page_num: page for page in parsed_doc.pages}
    safe: list[FieldCandidate] = []
    rejected: list[RejectedField] = []
    for candidate in candidates:
        problem: str | None = None
        page = pages.get(candidate.citation.page_num) if candidate.citation else None
        if (
            candidate.field_path in paths
            and candidate.status == "extracted"
            and candidate.citation is not None
            and page is not None
            and page.table_layouts is not None
        ):
            indexes = {token.token_id: i for i, token in enumerate(page.tokens)}
            cited = [indexes[t] for t in candidate.citation.token_ids if t in indexes]
            located = _locate(page, cited) if cited else None
            if located is not None:
                t, r, c = located
                problem = _period_problem(page.tables[t], page.table_layouts[t], r, c)
        if problem is None:
            safe.append(candidate)
        else:
            rejected.append(
                RejectedField(
                    field_path=candidate.field_path,
                    proposed_value=candidate.value,
                    proposed_citation=candidate.citation,
                    reason_code=ReasonCode.VALUE_MISMATCH,
                    reason_detail=f"Period mismatch: {problem}",
                )
            )
    return safe, rejected
