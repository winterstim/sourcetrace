"""Recognize table header rows (years, dates, currency signs, labels)."""

import re

YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_YEAR_CELL_RE = re.compile(r"^(?:fy\s*)?(?:19|20)\d{2}[a-z*)]*$", re.IGNORECASE)
_DATE_CELL_RE = re.compile(
    r"^(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}"
    r"(?:,\s*(?:19|20)\d{2})?|\d{1,2}/\d{1,2}/(?:19|20)?\d{2})$",
    re.IGNORECASE,
)
_PERIOD_LABEL_RE = re.compile(
    r"\b(?:ended|months?|weeks?|years?|fiscal|quarters?|as\s+of)\b", re.IGNORECASE
)
_SIGNS = frozenset({"$", "%", ")", "(", "—", "-"})


def is_header_cell(cell: str) -> bool:
    """A header cell is empty, a sign, a year, a date, a period label, or text without digits."""
    text = cell.strip()
    if not text or text in _SIGNS:
        return True
    if _YEAR_CELL_RE.match(text) or _DATE_CELL_RE.match(text) or _PERIOD_LABEL_RE.search(text):
        return True
    return not any(ch.isdigit() for ch in text)


def is_header_row(row: list[str]) -> bool:
    """A header row has only header cells after its first (label) cell."""
    return all(is_header_cell(cell) for cell in row[1:])
