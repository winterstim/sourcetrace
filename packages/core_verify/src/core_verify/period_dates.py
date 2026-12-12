"""Dates and durations named by table headers, captions, prose, and a report cover page.

The period guard compares what a cited cell is labelled with ("Three Months Ended
September 30, 2026") against the period the report itself covers. This module turns those
labels into comparable values: partial dates, durations counted in months, and the period end
and form type read from the cover page.
"""

import re
from dataclasses import dataclass
from datetime import date

from core_verify.models import ParsedDocument

MONTHS: dict[str, int] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_YEAR = r"(?:19|20)\d{2}"
_DATE_RE = re.compile(
    rf"\b(?P<mon>{_MONTH})\s*(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(?P<y>{_YEAR})(?!\d)"
    r"|(?<![\d/])(?P<m2>\d{1,2})/(?P<d2>\d{1,2})/(?P<y2>(?:19|20)\d{2}|\d{2})(?![\d/])"
    rf"|(?<![\d-])(?P<y3>{_YEAR})-(?P<m3>\d{{2}})-(?P<d3>\d{{2}})(?![\d-])"
    rf"|\b(?P<mon4>{_MONTH})\s*,?\s*(?P<y4>{_YEAR})(?!\d)",
    re.IGNORECASE,
)
_YEAR_ONLY_RE = re.compile(rf"(?<![\d,./-])(?P<y>{_YEAR})(?![\d,/-]|\.\d)")
_DURATION_RES: tuple[tuple[re.Pattern[str], int], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), months)
    for pattern, months in (
        (r"\b(?:three|3)\s+months?\b", 3),
        (r"\b(?:six|6)\s+months?\b", 6),
        (r"\b(?:nine|9)\s+months?\b", 9),
        (r"\b(?:twelve|12)\s+months?\b", 12),
        (r"\b(?:13|thirteen)\s+weeks?\b", 3),
        (r"\b(?:26|twenty[-\s]six)\s+weeks?\b", 6),
        (r"\b(?:39|thirty[-\s]nine)\s+weeks?\b", 9),
        (r"\b(?:52|53|fifty[-\s]two|fifty[-\s]three)\s+weeks?\b", 12),
        (r"\b(?:fiscal\s+)?years?\s+ended\b|\bfor\s+the\s+(?:fiscal\s+)?years?\b", 12),
        (r"\bquarters?\s+ended\b|\bquarterly\s+period\b", 3),
        (r"\b(?:1h|h1|2h|h2|first\s+half|second\s+half)\b", 6),
    )
)
# A year named by its fiscal label ("FY26", "fiscal 2025", "year 2025", "TTM") is twelve months
# only when the same text names no quarter, half or part of a year.
_FISCAL_YEAR_RE = re.compile(
    r"\bfy\s*'?\d{2,4}\b|\bfiscal\s+(?:year\s+)?(?:19|20)\d{2}\b"
    r"|\byear\s+(?:19|20)\d{2}\b|\bfull[- ]year\b|\b(?:ttm|ltm)\b",
    re.IGNORECASE,
)
_PART_OF_YEAR_RE = re.compile(
    r"\bq[1-4]\b|\bquarters?\b|\bquarterly\b|\bhalf\b|\b[hH][12]\b|\b[12][hH]\b|\bytd\b"
    r"|\b(?:three|3|six|6|nine|9)\s+months?\b|\b(?:13|26|39)\s+weeks?\b",
    re.IGNORECASE,
)
_QUARTER_LABEL_RE = re.compile(
    r"\bq([1-4])\s*[-/]?\s*(?:fy|fiscal)?\s*'?((?:19|20)?\d{2})\b", re.IGNORECASE
)
_FORM_RE = re.compile(r"\bform\s+10-?\s*([qk])\b", re.IGNORECASE)
_COVER_RE = re.compile(
    r"\b(?P<kind>quarterly\s+period|fiscal\s+year|year|period|quarter)\s+ended\s*:?\s*"
    rf"(?P<date>{_MONTH}\s*\d{{1,2}}\s*,?\s*{_YEAR})",
    re.IGNORECASE,
)
_COVER_STRICT_RE = re.compile(
    r"\bfor\s+the\s+(?P<kind>quarterly\s+period|fiscal\s+year|transition\s+period)\s+ended"
    rf"\s*:?\s*(?P<date>{_MONTH}\s*\d{{1,2}}\s*,?\s*{_YEAR})",
    re.IGNORECASE,
)
_COVER_FORM_WINDOW = 1200
_COVER_STRICT_PAGES = 15
_PROSE_FORM_RE = re.compile(
    r"\b(?:on|in|see|with|our|the|this)\s+form\s+10-?[qk]\w*(?:/a)?\s*,?\s*$", re.IGNORECASE
)
_FORM_TITLE_CASED_RE = re.compile(r"\bFORM\s+10-?\s*([QK])\b")
_FORM_TITLE_RE = re.compile(r"\bFORM\s+(10-[QK]\w*|[0-9]{1,2}-?[A-Z]\w*)")
_COVER_PAGES = 15
_UNIT_NOTE_RE = re.compile(r"\b(?:in|\$\s*in)\s+(?:millions|thousands|billions)\b", re.I)


@dataclass(frozen=True, order=True)
class PartialDate:
    """A date as far as a label states it; month and day may be missing."""

    year: int
    month: int | None = None
    day: int | None = None

    def key(self) -> tuple[int, int, int]:
        return (self.year, self.month or 0, self.day or 0)

    def is_full(self) -> bool:
        return self.month is not None and self.day is not None

    def matches(self, end: date) -> bool:
        """True when every stated part agrees with ``end``."""
        return (
            self.year == end.year
            and (self.month is None or self.month == end.month)
            and (self.day is None or self.day == end.day)
        )

    def __str__(self) -> str:
        if self.month is None:
            return str(self.year)
        if self.day is None:
            return f"{self.year:04d}-{self.month:02d}"
        return f"{self.year:04d}-{self.month:02d}-{self.day:02d}"


@dataclass(frozen=True)
class Span:
    """What a label says about a period: the dates it names and its length in months."""

    dates: tuple[PartialDate, ...] = ()
    months: frozenset[int] = frozenset()

    @property
    def date(self) -> PartialDate | None:
        return self.dates[0] if len(self.dates) == 1 else None


def _valid(year: int, month: int | None, day: int | None) -> PartialDate | None:
    if month is not None and not 1 <= month <= 12:
        return None
    if day is not None and not 1 <= day <= 31:
        return None
    return PartialDate(year, month, day)


def _two_digit_year(text: str) -> int:
    year = int(text)
    return year if year >= 100 else 2000 + year


def scan_dates(text: str) -> list[tuple[int, int, PartialDate]]:
    """Dates named in ``text`` with their character spans, in reading order.

    A bare year counts as a date of its own; a date keeps only the parts the text states.
    """
    found: list[tuple[int, int, PartialDate]] = []
    masked = list(text)
    for m in _DATE_RE.finditer(text):
        parsed: PartialDate | None = None
        if m.group("mon"):
            parsed = _valid(
                int(m.group("y")), MONTHS.get(m.group("mon")[:3].lower()), int(m.group("d"))
            )
        elif m.group("m2"):
            parsed = _valid(_two_digit_year(m.group("y2")), int(m.group("m2")), int(m.group("d2")))
        elif m.group("y3"):
            parsed = _valid(int(m.group("y3")), int(m.group("m3")), int(m.group("d3")))
        elif m.group("mon4"):
            parsed = _valid(int(m.group("y4")), MONTHS.get(m.group("mon4")[:3].lower()), None)
        if parsed is not None:
            found.append((m.start(), m.end(), parsed))
            for i in range(m.start(), m.end()):
                masked[i] = " "
    rest = "".join(masked)
    for m in _YEAR_ONLY_RE.finditer(rest):
        found.append((m.start(), m.end(), PartialDate(int(m.group("y")))))
    found.sort(key=lambda item: item[0])
    return found


def parse_dates(text: str) -> list[PartialDate]:
    """Dates named in ``text`` in reading order."""
    return [d for _s, _e, d in scan_dates(text)]


def parse_months(text: str) -> frozenset[int]:
    """Period lengths, in months, named in ``text`` ("nine months", "39 weeks", "year ended")."""
    found = {months for pattern, months in _DURATION_RES if pattern.search(text)}
    if _FISCAL_YEAR_RE.search(text) and not _PART_OF_YEAR_RE.search(text):
        found.add(12)
    return frozenset(found)


_FISCAL_YEAR_END_RE = re.compile(
    rf"\bfiscal\s+years?\s+(?:ended|ending|end(?:s)?\s+on)\s+(?:on\s+)?(?P<mon>{_MONTH})\s*\d{{1,2}}\b",
    re.IGNORECASE,
)
_DAY_TOLERANCE = 6


def stated_fiscal_year_end_month(parsed_doc: ParsedDocument) -> int | None:
    """The month a document says its fiscal year ends in ("the fiscal year ended January 26,
    2025", "fiscal year ending December 31, 2024"), or None when it names none or names two
    different months."""
    months: set[int] = set()
    for page in parsed_doc.pages:
        for found in _FISCAL_YEAR_END_RE.finditer(" ".join(page.text.split())):
            month = MONTHS.get(found.group("mon")[:3].lower())
            if month is not None:
                months.add(month)
    return months.pop() if len(months) == 1 else None


def fiscal_quarter_end(quarter: int, fiscal_year: int, year_end_month: int) -> tuple[int, int]:
    """(year, month) in which fiscal quarter ``quarter`` of fiscal year ``fiscal_year`` ends,
    for a fiscal year named by the calendar year it ends in and ending in ``year_end_month``."""
    index = fiscal_year * 12 + (year_end_month - 1) - 3 * (4 - quarter)
    return index // 12, index % 12 + 1


def ends_in(period_end: date, year: int, month: int) -> bool:
    """Whether a period ending ``period_end`` ends in the given month; a 52/53-week year that
    ends in the first days of the next month still ends in the month before."""
    if (period_end.year, period_end.month) == (year, month):
        return True
    if period_end.day > _DAY_TOLERANCE:
        return False
    previous = period_end.year * 12 + period_end.month - 2
    return (previous // 12, previous % 12 + 1) == (year, month)


def quarter_label(text: str) -> tuple[int, int] | None:
    """(quarter, year) of a lone "Q3 FY26" style label, or None when there is not exactly one."""
    found = {(int(m.group(1)), int(m.group(2))) for m in _QUARTER_LABEL_RE.finditer(text)}
    if len(found) != 1:
        return None
    quarter, year = found.pop()
    return quarter, year if year >= 100 else 2000 + year


def parse_span(text: str) -> Span:
    return Span(dates=tuple(parse_dates(text)), months=parse_months(text))


def is_section_row(row: list[str]) -> bool:
    """A row of one label cell that names a dated period, for example "Three Months Ended ..."."""
    if not row or not row[0].strip() or any(cell.strip() for cell in row[1:]):
        return False
    return bool(parse_dates(row[0]))


SIGNS = frozenset({"$", "%", ")", "(", "\u2014", "-", "\u2013"})


def has_period_text(rows: list[list[str]]) -> bool:
    """True when the rows name a date or a period length."""
    text = " ".join(" ".join(row) for row in rows)
    return bool(parse_dates(text) or parse_months(text))


def has_column_labels(rows: list[list[str]]) -> bool:
    """True when some row labels columns, that is, has text beyond its first cell."""
    return any(
        cell.strip() and cell.strip() not in SIGNS and not is_scale_or_unit_note(cell)
        for row in rows
        if not is_section_row(row)
        for cell in row[1:]
    )


def is_scale_or_unit_note(text: str) -> bool:
    return bool(_UNIT_NOTE_RE.search(text))


@dataclass(frozen=True)
class DocumentPeriod:
    """Period end and form kind of a periodic report, and whether its sources agree."""

    end: date | None = None
    form: str | None = None
    consistent: bool = True
    # Month (1-12) in which the fiscal year ends, when the document or the record of an annual
    # report says so; None when it is not known.
    fiscal_year_end_month: int | None = None

    @property
    def known(self) -> bool:
        return self.end is not None and self.consistent

    @property
    def periodic(self) -> bool:
        """True for a quarterly or annual report, whose period must be pinned down."""
        return self.form in ("Q", "K")

    @property
    def expected_months(self) -> int | None:
        return {"Q": 3, "K": 12}.get(self.form or "")


def normalize_form(form_type: str | None) -> str | None:
    """ "10-Q", "10-Q/A", "10-K405" -> "Q"/"K"; anything else is not a periodic report."""
    text = (form_type or "").strip().upper().replace(" ", "")
    if text.startswith("10-Q"):
        return "Q"
    if text.startswith("10-K"):
        return "K"
    return None


def _to_date(parsed: PartialDate | None) -> date | None:
    if parsed is None or not parsed.is_full():
        return None
    try:
        return date(parsed.year, parsed.month or 1, parsed.day or 1)
    except ValueError:
        return None


def _cover_form(text: str, start: int, kind: str) -> str | None:
    forms = _FORM_RE.findall(text[max(0, start - _COVER_FORM_WINDOW) : start])
    if forms:
        return normalize_form("10-" + forms[-1])
    if kind.startswith("quarter"):
        return "Q"
    if kind.startswith("fiscal"):
        return "K"
    return None


def _read_cover(parsed_doc: ParsedDocument) -> tuple[date | None, str | None, bool]:
    """Period end and form from the cover page, and whether the cover agrees with itself.

    The cover sentence ("For the quarterly period ended ..." or "For the fiscal year ended
    ...") under a "FORM 10-Q/10-K" title is preferred; hidden XBRL header text and an earlier
    sentence that merely mentions a period (a risk factor, a prior-year note) never match it.
    Only the first pages count, and the title must be capitalised as on a cover ("FORM 10-Q"),
    so prose such as "our Annual Report on Form 10-K for the fiscal year ended ..." never
    matches. Two cover sentences naming different dates make the period unusable. Only when no such
    sentence exists is the first looser "period ended" phrase used.
    """
    strict: list[tuple[date | None, str | None]] = []
    for page in parsed_doc.pages[:_COVER_STRICT_PAGES]:
        text = " ".join(page.text.split())
        for match in _COVER_STRICT_RE.finditer(text):
            before = text[max(0, match.start() - _COVER_FORM_WINDOW) : match.start()]
            titles = _FORM_TITLE_CASED_RE.findall(before)
            if not titles or _PROSE_FORM_RE.search(before[-60:]):
                continue
            end = _to_date(next(iter(parse_dates(match.group("date"))), None))
            strict.append((end, normalize_form("10-" + titles[-1])))
    if strict:
        ends = {end for end, _form in strict}
        forms = {form for _end, form in strict}
        if len(ends) > 1 or len(forms) > 1:
            return None, None, False
        return strict[0][0], strict[0][1], True
    for page in parsed_doc.pages[:_COVER_PAGES]:
        text = " ".join(page.text.split())
        loose = _COVER_RE.search(text)
        if loose is None:
            continue
        end = _to_date(next(iter(parse_dates(loose.group("date"))), None))
        return end, _cover_form(text, loose.start(), loose.group("kind").lower()), True
    return None, None, True


def document_period(
    parsed_doc: ParsedDocument,
    *,
    period_end: date | None = None,
    form_type: str | None = None,
) -> DocumentPeriod:
    """Period end and form of a periodic report from its cover page and trusted metadata.

    Metadata and the cover line must agree where both exist; a disagreement leaves the period
    unusable so that every period-sensitive citation fails closed.
    """
    cover_end, cover_form, cover_consistent = _read_cover(parsed_doc)
    if cover_form is None:
        # A title such as "FORM 10-Q" also marks a periodic report whose period line is lost.
        for page in parsed_doc.pages[:_COVER_PAGES]:
            title = _FORM_TITLE_RE.search(page.text)
            if title is not None:
                cover_form = normalize_form(title.group(1))
                break
    meta_form = normalize_form(form_type)
    consistent = cover_consistent
    if period_end is not None and cover_end is not None and period_end != cover_end:
        consistent = False
    if meta_form is not None and cover_form is not None and meta_form != cover_form:
        consistent = False
    end = period_end or cover_end
    form = meta_form or cover_form
    # An annual report ends in the month its fiscal year ends; any report may say so in words.
    year_end_month = end.month if form == "K" and end is not None else None
    if year_end_month is None:
        year_end_month = stated_fiscal_year_end_month(parsed_doc)
    return DocumentPeriod(
        end=end, form=form, consistent=consistent, fiscal_year_end_month=year_end_month
    )


def _compatible(a: PartialDate, b: PartialDate) -> bool:
    if a.year != b.year:
        return False
    if a.month is None or b.month is None:
        return True
    return a.month == b.month and (a.day is None or b.day is None or a.day == b.day)


def merge_compatible(dates: list[PartialDate]) -> list[PartialDate]:
    """Collapse a bare year (or month) and a fuller date of the same period into one date."""
    merged: list[PartialDate] = []
    for item in dates:
        for i, other in enumerate(merged):
            if _compatible(item, other):
                merged[i] = max(item, other, key=PartialDate.key)
                break
        else:
            merged.append(item)
    return merged
