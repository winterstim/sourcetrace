"""Recognize table header rows (years, dates, currency signs, labels)."""

import re

YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_YEAR_CELL_RE = re.compile(r"^(?:fy\s*)?(?:19|20)\d{2}[a-z*)]*$", re.IGNORECASE)
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE_CELL_RE = re.compile(
    rf"^(?:{_MONTH}\s+\d{{1,2}}(?:\s*,\s*(?:19|20)\d{{2}})?\s*,?"
    r"|\d{1,2}/\d{1,2}/(?:19|20)?\d{2})$",
    re.IGNORECASE,
)
# Digit groups that may appear in a header cell: years, "June 30", quarters, "52 weeks",
# fiscal-year shorthand and footnote markers such as "(1)".
_PERIOD_NUMBER_RE = re.compile(
    r"(?<!\d)(?:19|20)\d{2}(?!\d)"
    rf"|\b{_MONTH}\s+\d{{1,2}}(?!\d)"
    r"|(?<!\d)\d{1,2}/\d{1,2}/(?:19|20)?\d{2}(?!\d)"
    r"|\bq[1-4]\b|\bfy\s*\d{2}\b"
    r"|\b\d{1,2}\s*(?:weeks?|months?|days?)\b"
    r"|\blevels?\s*\d\b"
    r"|\(\d{1,2}\)",
    re.IGNORECASE,
)
_PERIOD_LABEL_RE = re.compile(
    r"\b(?:ended|months?|weeks?|years?|fiscal|quarters?|as\s+of)\b", re.IGNORECASE
)
# A plain length ("8 years", "1-3 years", "over 6 months") is a value, not a period label.
_BARE_DURATION_RE = re.compile(
    r"^(?:(?:over|under|more\s+than|less\s+than|up\s+to|within)\s+)?\d+(?:\.\d+)?"
    r"(?:\s*(?:-|to)\s*\d+(?:\.\d+)?)?\s*(?:years?|months?)$",
    re.IGNORECASE,
)
_SIGNS = frozenset({"$", "%", ")", "(", "—", "-"})


def is_header_cell(cell: str) -> bool:
    """A header cell is empty, a sign, a year, a date, a period label, or text without digits."""
    text = cell.strip()
    if not text or text in _SIGNS:
        return True
    if _BARE_DURATION_RE.match(text):
        return False
    if _YEAR_CELL_RE.match(text) or _DATE_CELL_RE.match(text) or _PERIOD_LABEL_RE.search(text):
        return True
    return not any(ch.isdigit() for ch in _PERIOD_NUMBER_RE.sub(" ", text))


def is_header_row(row: list[str]) -> bool:
    """A header row has only header cells after its first (label) cell."""
    return all(is_header_cell(cell) for cell in row[1:])
