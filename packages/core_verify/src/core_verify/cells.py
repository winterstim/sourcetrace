"""Cell guard: a cited number must be the whole of one cell, and an amount, not a percentage.

A citation is a set of tokens, and nothing ties it to the cell it came from. Citing the digits
of "( 654 )" drops the sign, citing the last digits of one cell and the first of the next
fuses two figures into a third, and a cell followed by "%" is a share, not an amount. Using
the token geometry recorded at parse time, the cited tokens are held against the cell that
contains them.
"""

import re
from collections.abc import Collection

from core_verify.labels import caption_of, heading_above, normalize_label, row_label
from core_verify.models import (
    FieldCandidate,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    RejectedField,
)
from core_verify.periods import text_only_heading
from core_verify.prose import has_digit, token_indexes

_CURRENCY_ONLY_RE = re.compile(r"^(?:[$€£¥]|us\$|usd|eur|gbp)$", re.IGNORECASE)
_PERCENT_WORDS_RE = re.compile(
    r"\bpercent(?:age|ages)?\b|\bas a percent\b|%\s+of\b|\bin percent\b", re.IGNORECASE
)
_PERCENT_CAPTION_RE = re.compile(
    r"\bas a percent(?:age)?\b|\bpercent(?:age)? of\b|\bin percent\b|%\s+of\b", re.IGNORECASE
)
_DASHES = frozenset({"\u2014", "\u2013", "-"})
_Cell = tuple[int, int, int]


def _cell_of(page: ParsedPage, index: int) -> _Cell | None:
    """(table, row, cell) of the innermost cell containing token ``index``."""
    layouts = page.table_layouts
    if layouts is None or len(layouts) != len(page.tables):
        return None
    best: _Cell | None = None
    best_width: int | None = None
    for t, layout in enumerate(layouts):
        if not layout.start <= index < layout.end or len(layout.cells) != len(page.tables[t]):
            continue
        width = layout.end - layout.start
        if best_width is not None and width >= best_width:
            continue
        for r, row in enumerate(layout.cells):
            for c, (lo, hi, _col, _span) in enumerate(row):
                if lo <= index < hi:
                    best, best_width = (t, r, c), width
    return best


def _is_percent_mark(text: str) -> bool:
    plain = text.strip()
    return plain.startswith("%") or plain.startswith(")%")


def _next_text(row: list[str], cell_i: int) -> str | None:
    for text in row[cell_i + 1 :]:
        if text.strip():
            return text
    return None


def _followed_by_percent(row: list[str], cell_i: int) -> bool:
    following = _next_text(row, cell_i)
    return following is not None and _is_percent_mark(following)


def _block_rows(table: list[list[str]], row_i: int) -> range:
    """Rows between the headings above and below ``row_i``."""
    first = 0
    for r in range(row_i - 1, -1, -1):
        if text_only_heading(table[r]) is not None:
            first = r + 1
            break
    last = len(table)
    for r in range(row_i + 1, len(table)):
        if text_only_heading(table[r]) is not None:
            last = r
            break
    return range(first, last)


def _value_cells(row: list[str]) -> list[int]:
    """Cells of a row that hold a figure: digits, or a dash standing for none."""
    return [
        i for i, text in enumerate(row) if i > 0 and (has_digit(text) or text.strip() in _DASHES)
    ]


def percent_problem(page: ParsedPage, cell: _Cell) -> str | None:
    """Why the cell holds a percentage rather than an amount, or None."""
    t, row_i, cell_i = cell
    layouts = page.table_layouts
    assert layouts is not None
    table = page.tables[t]
    layout = layouts[t]
    row = table[row_i]
    if "%" in row[cell_i] or _followed_by_percent(row, cell_i):
        return "the cited cell is a percentage"
    label = row_label(table, row_i, cell_i)
    if label is not None and _PERCENT_WORDS_RE.search(normalize_label(label)):
        return f"row {label!r} is a percentage row"
    heading = heading_above(table, row_i)
    if heading is not None and _PERCENT_WORDS_RE.search(normalize_label(heading)):
        return f"the block {heading!r} is a percentage block"
    if _PERCENT_CAPTION_RE.search(caption_of(page, layout)):
        return "the table is introduced as percentages"
    col = layout.cells[row_i][cell_i][2]
    values = _value_cells(row)
    ordinal = values.index(cell_i) if cell_i in values else -1
    for r in _block_rows(table, row_i):
        other = _value_cells(table[r])
        for c in other:
            if (c == cell_i and r == row_i) or not _followed_by_percent(table[r], c):
                continue
            same_col = col >= 0 and layout.cells[r][c][2] == col
            same_place = ordinal >= 0 and len(other) == len(values) and other.index(c) == ordinal
            if same_col or same_place:
                return "the cited cell is in a column of percentages"
    return None


def cell_problem(page: ParsedPage, token_ids: list[str], *, amount: bool) -> str | None:
    """Why the cited tokens are not exactly one cell's number, or None."""
    cited = token_indexes(page, token_ids)
    numeric = [i for i in cited if has_digit(page.tokens[i].text)]
    if not numeric or page.table_layouts is None:
        return None
    cells = {_cell_of(page, i) for i in numeric}
    if len(cells) > 1:
        return "the cited numbers lie in different cells"
    (cell,) = cells
    if cell is None:
        return None
    t, row_i, cell_i = cell
    assert page.table_layouts is not None
    lo, hi, _col, _span = page.table_layouts[t].cells[row_i][cell_i]
    missing = [
        page.tokens[i].text
        for i in range(lo, hi)
        if i not in set(cited) and not _CURRENCY_ONLY_RE.match(page.tokens[i].text)
    ]
    if missing:
        return f"the citation leaves out {' '.join(missing)!r} of the cell"
    if amount:
        return percent_problem(page, cell)
    return None


def apply_cell_guard(
    parsed_doc: ParsedDocument,
    candidates: list[FieldCandidate],
    amount_field_paths: Collection[str] = (),
) -> tuple[list[FieldCandidate], list[RejectedField]]:
    """Reject numeric candidates that cite part of a cell, several cells, or a percentage.

    The first two checks hold for every number and currency candidate; the percentage check
    only for ``amount_field_paths``, the fields that are amounts read from tables.
    """
    pages = {page.page_num: page for page in parsed_doc.pages}
    amounts = set(amount_field_paths)
    safe: list[FieldCandidate] = []
    rejected: list[RejectedField] = []
    for candidate in candidates:
        page = pages.get(candidate.citation.page_num) if candidate.citation else None
        problem: str | None = None
        if (
            candidate.status == "extracted"
            and candidate.value_type in ("number", "currency")
            and candidate.citation is not None
            and page is not None
        ):
            problem = cell_problem(
                page, candidate.citation.token_ids, amount=candidate.field_path in amounts
            )
        if problem is None:
            safe.append(candidate)
        else:
            rejected.append(
                RejectedField(
                    field_path=candidate.field_path,
                    proposed_value=candidate.value,
                    proposed_citation=candidate.citation,
                    reason_code=ReasonCode.VALUE_MISMATCH,
                    reason_detail=f"Cell mismatch: {problem}",
                )
            )
    return safe, rejected
