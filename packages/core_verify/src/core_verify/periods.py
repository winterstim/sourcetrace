"""Period guard: a cited cell must belong to the period the report covers.

Financial tables list several fiscal periods side by side, and a model can cite the prior-year
cell with a perfectly matching number. Using the token geometry recorded at parse time, a
cited cell is mapped to its column header (and to the stacked section row above it, such as
"Three Months Ended Oct 25, 2026") and judged on three things: its period end must be the
latest of the table and equal the period end of the document (cover page or metadata), its
length must be the length the form reports (three months for a 10-Q, a year for a 10-K), and
in a table of segments it must be the total column. Citations that are not in a table must
carry a matching period phrase of their own. Pages with tables but no recorded geometry
(PDF) are not judged.
"""

import re
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import date

from core_verify.models import (
    FieldCandidate,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    RejectedField,
    TableLayout,
)
from core_verify.period_dates import (
    SIGNS,
    DocumentPeriod,
    PartialDate,
    Span,
    document_period,
    ends_in,
    fiscal_quarter_end,
    has_column_labels,
    has_period_text,
    is_scale_or_unit_note,
    is_section_row,
    merge_compatible,
    parse_dates,
    parse_months,
    parse_span,
    quarter_label,
    scan_dates,
)
from core_verify.table_headers import YEAR_RE, is_header_row

_MAX_HEADER_ROWS = 8
_CAPTION_TOKENS = 40
_PERIOD_PHRASE_RE = re.compile(
    r"(?:\b(?:ended|ending|as\s+of|fiscal(?:\s+year)?)\b)(?:[^.;:]|\.(?=\s*\d)){0,80}",
    re.IGNORECASE,
)
_PERIOD_KEYWORD_RE = re.compile(r"\b(?:ended|ending|as\s+of|fiscal(?:\s+year)?)\b", re.IGNORECASE)
_SENTENCE_END_RE = re.compile(r"[.!?]\s+(?=[A-Z])")
_NOT_A_PERIOD_RE = re.compile(
    r"\b(?:change|variance|prior|versus|vs\.?|increase|decrease|growth|difference"
    r"|percent(?:age)?s?|margin|mix)\b|%",
    re.IGNORECASE,
)
_QUARTER_RE = re.compile(
    r"\b(?:three|3|thirteen|13)\s+(?:months?|weeks?)\b|\bquarters?\b|\bquarterly\b",
    re.IGNORECASE,
)
_ANNUAL_RE = re.compile(
    r"\b(?:year|years|twelve\s+months|12\s+months|fiscal\s+year|52\s+weeks|53\s+weeks)\b",
    re.IGNORECASE,
)

# Tokens of a column that covers a part of a year, or a running total, however it is dated.
_PARTIAL_PERIOD_RE = re.compile(
    r"\bq[1-4]\b|\b(?:first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter\b|\bytd\b"
    r"|\byear[- ]to[- ]date\b|\bcumulative\b|\binception\b|\bquarters?\b|\bquarterly\b",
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


def locate_cell(page: ParsedPage, token_indexes: list[int]) -> tuple[int, int, int] | None:
    """Find (table, row, cell) holding the first cited token that contains a digit."""
    return _locate(page, token_indexes)


def _has_digit(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def _covering(row: list[_Cell], col: int) -> list[int]:
    return [i for i, (_lo, _hi, c, span) in enumerate(row) if c >= 0 and c <= col < c + span]


def _years(text: str) -> list[int]:
    return [int(m) for m in YEAR_RE.findall(text)]


def _period_years(text: str) -> list[int]:
    """Distinct years named by "ended ..."/"as of ..." phrases in ``text``, in reading order."""
    years: list[int] = []
    for phrase in _PERIOD_PHRASE_RE.findall(text):
        for year in _years(phrase):
            if year not in years:
                years.append(year)
    return years


def _page_latest_year(page: ParsedPage, own: list[int]) -> int:
    """Most recent period year named in any table header of the page (including ``own``)."""
    latest = max(own, default=0)
    for table in page.tables:
        for row in table[:_MAX_HEADER_ROWS]:
            if not is_header_row(row):
                break
            for text in row:
                latest = max(latest, *(_years(text) or [0]))
    return latest


_SIGNS = SIGNS
_PERIODISH_RE = re.compile(
    r"\b(?:ended|ending|months?|weeks?|years?|quarters?|fiscal|as\s+of|unaudited|audited|period|date)\b"
    r"|\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.IGNORECASE,
)
_OPENING_RE = re.compile(r"\b(?:beginning|opening)\b", re.IGNORECASE)
_LETTERS_RE = re.compile(r"[A-Za-z]{3}")
_TOTAL_LABEL_RE = re.compile(r"\b(?:total|consolidated)\b", re.IGNORECASE)
_AMOUNT_RE = re.compile(r"[$€£]\s?\d")
_PROSE_BEFORE_TOKENS = 120
_PROSE_AFTER_TOKENS = 15
_PROSE_PHRASE_CHARS = 70


@dataclass(frozen=True)
class CellRank:
    """How firmly a cited cell is pinned to the document period (higher is firmer)."""

    full_date: bool = False
    total_column: bool = False

    def key(self) -> tuple[int, int]:
        return (int(self.full_date), int(self.total_column))


@dataclass(frozen=True)
class Judgement:
    """Outcome of the period guard for one citation."""

    problem: str | None = None
    rank: CellRank = CellRank()


def _older(a: PartialDate, b: PartialDate) -> bool:
    """True when ``a`` is certainly an earlier period than ``b`` at their shared precision."""
    if a.year != b.year:
        return a.year < b.year
    if a.month is None or b.month is None or a.month == b.month:
        if a.month is None or b.month is None or a.day is None or b.day is None:
            return False
        return a.day < b.day
    return a.month < b.month


@dataclass(frozen=True)
class _Labels:
    global_texts: list[str]
    covering: list[str]
    placed: bool
    cells: tuple[tuple[int, int], ...] = ()


def _hits(
    layout: TableLayout,
    h: int,
    entries: list[int],
    col: int,
    ordinal: int,
    n_values: int,
) -> list[int] | None:
    """Cells of header row ``h`` that label the cited column, or None when it cannot be told.

    One header cell per value column pairs them by position; otherwise the recorded column
    geometry decides; a lone cell labels every column.
    """
    if len(entries) == n_values:
        return [entries[ordinal]]
    if col >= 0:
        found = [
            i
            for i in entries
            if layout.cells[h][i][2] >= 0
            and layout.cells[h][i][2] <= col < layout.cells[h][i][2] + layout.cells[h][i][3]
        ]
        if found or len(entries) != 1:
            return found
    if len(entries) == 1:
        return entries
    return None


def _header_labels(
    table: list[list[str]],
    layout: TableLayout,
    hdr: list[int],
    row_i: int,
    cell_i: int,
    ordinal: int,
    n_values: int,
) -> _Labels:
    """Header texts that label the column of ``table[row_i][cell_i]``."""
    col = layout.cells[row_i][cell_i][2]
    global_texts: list[str] = []
    covering: list[str] = []
    cells: list[tuple[int, int]] = []
    placed = True
    for h in hdr:
        row = table[h]
        if is_section_row(row):
            continue
        if row and row[0].strip() and not is_scale_or_unit_note(row[0]):
            global_texts.append(row[0])
        entries = [i for i, t in enumerate(row) if i > 0 and t.strip() and t.strip() not in _SIGNS]
        if not entries:
            continue
        found = _hits(layout, h, entries, col, ordinal, n_values)
        if found is None:
            placed = False
            found = []
        hits = found
        covering.extend(row[i] for i in hits)
        cells.extend((h, i) for i in hits)
    return _Labels(global_texts, covering, placed, tuple(cells))


def _column_span(labels: _Labels) -> Span:
    """Period of a column: its own labels, with the table-wide label cells filling gaps."""
    joined = parse_span(" ".join([*labels.global_texts, *labels.covering]))
    own = parse_span(" ".join(labels.covering))
    dates = merge_compatible(list(joined.dates))
    if len(dates) > 1:
        dates = merge_compatible(list(own.dates))
    months = joined.months if len(joined.months) <= 1 else own.months
    return Span(dates=tuple(dates), months=months)


_PERCENT_RE = re.compile(r"%|\bpercent(?:age)?s?\b", re.IGNORECASE)


def _is_percent_column(table: list[list[str]], labels: _Labels, row_i: int, cell_i: int) -> bool:
    """Whether a column shows percentages, by its header words or by the cell of the row."""
    return bool(_PERCENT_RE.search(" ".join(labels.covering)) or "%" in table[row_i][cell_i])


def _dated_cells(table: list[list[str]], labels: _Labels) -> frozenset[tuple[int, int]]:
    """Header cells of a column that name a date."""
    return frozenset((h, i) for h, i in labels.cells if parse_dates(table[h][i]))


def _column_period(
    table: list[list[str]], labels: _Labels, dated: frozenset[tuple[int, int]]
) -> tuple[tuple[tuple[int, int, int], ...], frozenset[int]]:
    """The dates named by the dated header cells of a column and the period lengths named by
    any of its header cells (the length often sits in a row of its own above the dates)."""
    dates = " ".join(table[h][i] for h, i in sorted(dated))
    lengths = parse_months(" ".join(labels.covering))
    return tuple(sorted(d.key() for d in parse_dates(dates))), lengths


def _segment_label_count(table: list[list[str]], hdr: list[int]) -> int:
    """Number of header cells that name something other than a period (a segment column)."""
    segments = 0
    for h in hdr:
        row = table[h]
        if is_section_row(row):
            continue
        for i, text in enumerate(row):
            plain = text.strip()
            if (
                i > 0
                and plain
                and plain not in _SIGNS
                and _LETTERS_RE.search(plain)
                and not parse_dates(plain)
                and not _PERIODISH_RE.search(plain)
                and not _NOT_A_PERIOD_RE.search(plain)
                and not is_scale_or_unit_note(plain)
            ):
                segments += 1
    return segments


_HEADER_STOP_WORDS = frozenset(
    {
        *("a", "an", "and", "as", "at", "by", "end", "for", "in", "of", "on", "or", "s"),
        *("the", "to"),
        *("ended", "ending", "since", "total", "consolidated", "fiscal", "fy", "ytd", "us", "usd"),
        *("cumulative", "inception", "unaudited", "audited", "note", "notes", "actual", "amount"),
        *("amounts", "reported", "restated", "previously", "dollars", "dollar"),
        *("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"),
        *("eleven", "twelve", "thirteen", "twenty", "twenty-six", "fifty", "fifty-two"),
        *("fifty-three",),
        *("days", "day", "first", "second", "third", "fourth", "half", "latest", "current"),
    }
)
_HEADER_WORD_RE = re.compile(r"[a-z]+(?:['\u2019][a-z]+)?", re.IGNORECASE)
_Q_TOKEN_RE = re.compile(r"\bq[1-4]\b|\bfy\s*\d{2}\b", re.IGNORECASE)


def header_names_something_else(text: str) -> bool:
    """Whether a column header says more than a period, "total" or "consolidated".

    A header such as "Cloud 2025" or "Parent" names the thing the column adds up (a segment, an
    entity); its figures are not those of the whole.
    """
    plain = text.strip()
    if not plain or is_scale_or_unit_note(plain) or _NOT_A_PERIOD_RE.search(plain):
        return False
    stripped = _Q_TOKEN_RE.sub(" ", _PERIODISH_RE.sub(" ", plain))
    stripped = " ".join(span for span in re.split(r"\d+", stripped))
    for word in _HEADER_WORD_RE.findall(stripped):
        low = word.casefold().replace("\u2019", "'")
        if low not in _HEADER_STOP_WORDS and low.rstrip("s") not in _HEADER_STOP_WORDS:
            return True
    return False


def has_segment_columns(table: list[list[str]]) -> bool:
    """True when the leading header rows of ``table`` name two or more non-period columns."""
    header_rows = 0
    while header_rows < min(len(table), _MAX_HEADER_ROWS) and is_header_row(table[header_rows]):
        header_rows += 1
    return _segment_label_count(table, list(range(header_rows))) >= 2


def _segment_problem(
    table: list[list[str]],
    layout: TableLayout,
    hdr: list[int],
    row_i: int,
    cell_i: int,
    ordinal: int,
    n_values: int,
) -> str | None:
    """A table whose columns are segments is only quoted from its total column."""
    col = layout.cells[row_i][cell_i][2]
    for h in hdr:
        row = table[h]
        if is_section_row(row):
            continue
        entries = [i for i, t in enumerate(row) if i > 0 and t.strip() and t.strip() not in _SIGNS]
        hits = _hits(layout, h, entries, col, ordinal, n_values) or []
        if any(header_names_something_else(row[i]) for i in hits):
            return "cited column is a segment column, named by something other than a period"
    segments = _segment_label_count(table, hdr)
    if segments < 2:
        return None
    for h in hdr:
        row = table[h]
        if is_section_row(row):
            continue
        entries = [i for i, t in enumerate(row) if i > 0 and t.strip() and t.strip() not in _SIGNS]
        hits = _hits(layout, h, entries, col, ordinal, n_values) or []
        if any(_TOTAL_LABEL_RE.search(row[i]) and not _PERIODISH_RE.search(row[i]) for i in hits):
            return None
    return "cited column is a segment column, not the total column of the table"


_CAPTION_BREAK_RE = re.compile(r"[.!?][\"')]*\s+(?=[A-Z(\[$])")


_CAPTION_NOTE_WORDS = 8
_CAPTION_KEYWORD_RE = re.compile(
    r"\b(?:ended|ending|as\s+of|fiscal|years?|months?|quarters?|weeks?)\b", re.IGNORECASE
)
_NOT_HEADING_WORDS = frozenset(
    {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}
)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\u2019-]*")


_NOTE_START_RE = re.compile(
    r"^\(|^(?:unaudited|audited|restated|amounts?|figures?|dollars?|in\s+(?:millions|thousands|"
    r"billions)|expressed|presented|stated|except|all\s+(?:amounts|figures)|usd|\$)\b",
    re.IGNORECASE,
)
_HEADING_WORDS = frozenset(
    {*("for", "the", "year", "years", "fiscal", "financial", "calendar", "month", "months"),
     *("week", "weeks", "quarter", "three", "six", "nine", "twelve", "thirteen", "ended"),
     *("ending", "as", "of", "and", "period", "at", "to", "through", "full")}
)  # fmt: skip


def _is_note(sentence: str) -> bool:
    """A few words that name no period and read as a note, such as "(Unaudited)" or "Amounts in
    millions"; a following full sentence ("See the Quarterly Results Below.") is not one."""
    stripped = sentence.strip()
    return (
        len(stripped.split()) <= _CAPTION_NOTE_WORDS
        and _CAPTION_KEYWORD_RE.search(stripped) is None
        and _NOTE_START_RE.match(stripped) is not None
    )


def _is_heading(sentence: str) -> bool:
    """Whether a sentence is a title, not a statement: "Three Months Ended September 30, 2025", or
    a period heading in sentence case, "For the year ended December 31, 2024"."""
    words = [w for w in _WORD_RE.findall(sentence) if w.casefold() not in _NOT_HEADING_WORDS]
    if bool(words) and all(w[0].isupper() for w in words):
        return True
    dates = scan_dates(sentence)
    if not dates:
        return False
    rest = sentence
    for start, end, _ in reversed(dates):
        rest = f"{rest[:start]} {rest[end:]}"
    leftovers = [w.casefold() for w in re.findall(r"[A-Za-z]+", rest)]
    return bool(leftovers) and all(w in _HEADING_WORDS for w in leftovers)


def _nearest_caption(text: str) -> str:
    """The last sentence of the words above a table: what captions it, not the paragraph before.

    A title and the note under it ("Three Months Ended September 30, 2025. (Unaudited)") are one
    caption: a note of a few words that names no period does not cut the title off.
    """
    breaks = list(_CAPTION_BREAK_RE.finditer(text))
    while breaks:
        last = breaks[-1]
        before = text[(breaks[-2].end() if len(breaks) > 1 else 0) : last.start() + 1]
        if _is_note(text[last.end() :]) and _is_heading(before):
            breaks.pop()
            continue
        return text[last.end() :]
    return text


def _caption_span(page: ParsedPage | None, layout: TableLayout) -> Span:
    """Period named by the last "ended ..."/"as of ..." phrase right above the table."""
    if page is None:
        return Span()
    previous_end = max(
        (other.end for other in page.table_layouts or [] if other.end <= layout.start), default=0
    )
    first = max(previous_end, layout.start - _CAPTION_TOKENS)
    text = _nearest_caption(" ".join(token.text for token in page.tokens[first : layout.start]))
    keywords = list(_PERIOD_KEYWORD_RE.finditer(text))
    if not keywords:
        return Span()
    last = keywords[-1].start()
    phrase = _PERIOD_PHRASE_RE.match(text, last)
    stop = phrase.end() if phrase else len(text)
    # The length ("Year" in "Year Ended ...") may sit just before the keyword.
    return Span(
        dates=tuple(parse_dates(text[last:stop])),
        months=parse_months(text[max(0, last - 30) : stop]),
    )


def _caption_text(page: ParsedPage | None, layout: TableLayout) -> str:
    """The words right above the table, up to the previous table."""
    if page is None:
        return ""
    previous_end = max(
        (other.end for other in page.table_layouts or [] if other.end <= layout.start), default=0
    )
    first = max(previous_end, layout.start - _CAPTION_TOKENS)
    return _nearest_caption(" ".join(token.text for token in page.tokens[first : layout.start]))


def _duration_problem(
    cited: frozenset[int], table_months: set[int], doc: DocumentPeriod | None
) -> str | None:
    expected = doc.expected_months if doc is not None else None
    if expected is None:
        # Form unknown: a quarterly column is only judged against an annual one in its table.
        if cited == {3} and 12 in table_months:
            return "cited column is quarterly while the table has an annual column"
        return None
    form = "quarterly" if expected == 3 else "annual"
    if len(cited) > 1:
        return "the length of the cited period cannot be determined"
    if cited and expected not in cited:
        (months,) = cited
        return f"cited column covers {months} months but the {form} report states {expected}"
    if not cited and table_months:
        return "the length of the cited period cannot be determined"
    return None


def _period_runs(table: list[list[str]], first: int, stop: int) -> list[tuple[int, int]]:
    """Runs of consecutive header-like rows with period information in ``table[first:stop]``."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for r in range(first, stop + 1):
        row = table[r] if r < stop else None
        if row is not None and is_header_row(row) and any(c.strip() for c in row):
            start = r if start is None else start
        elif start is not None:
            if has_period_text(table[start:r]):
                runs.append((start, r))
            start = None
    return runs


def _unusable_period(doc: DocumentPeriod | None) -> str | None:
    """Why a report's period cannot be relied on, or None."""
    if doc is None:
        return None
    if not doc.consistent:
        return "the document period differs between its cover page and its record"
    return None


def column_header_texts(
    table: list[list[str]], layout: TableLayout, row_i: int, cell_i: int
) -> tuple[list[str], int]:
    """Header texts that label the column of a cell, and the number of value columns of its row."""
    header_rows = 0
    while (
        header_rows < min(row_i, _MAX_HEADER_ROWS)
        and header_rows < len(table)
        and is_header_row(table[header_rows])
    ):
        header_rows += 1
    if row_i < header_rows or row_i >= len(table):
        return [], 0
    value_cells = [i for i, text in enumerate(table[row_i]) if i > 0 and _has_digit(text)]
    if cell_i not in value_cells:
        return [], 0
    hdr = list(range(header_rows))
    runs = _period_runs(table, header_rows, row_i)
    block = [(a, b) for a, b in runs if has_column_labels(table[a:b])]
    if block:
        hdr = list(range(*block[-1]))
    labels = _header_labels(
        table, layout, hdr, row_i, cell_i, value_cells.index(cell_i), len(value_cells)
    )
    return [*labels.global_texts, *labels.covering], len(value_cells)


def _judge_cell(
    table: list[list[str]],
    layout: TableLayout,
    row_i: int,
    cell_i: int,
    page: ParsedPage | None = None,
    doc: DocumentPeriod | None = None,
) -> Judgement:
    """Judge a cited table cell against the period of the table and of the document."""
    unusable = _unusable_period(doc)
    if unusable is not None:
        return Judgement(unusable)
    header_rows = 0
    while (
        header_rows < min(row_i, _MAX_HEADER_ROWS)
        and header_rows < len(table)
        and is_header_row(table[header_rows])
    ):
        header_rows += 1
    if row_i < header_rows or row_i >= len(table):
        return Judgement()
    data = table[row_i]
    value_cells = [i for i, text in enumerate(data) if i > 0 and _has_digit(text)]
    if cell_i not in value_cells:
        return Judgement()
    ordinal = value_cells.index(cell_i)
    n_values = len(value_cells)

    # A header block repeated further down (a prior-year block under the current one) labels
    # the rows below it in place of the leading header.
    hdr = list(range(header_rows))
    runs = _period_runs(table, header_rows, row_i)
    block = [(a, b) for a, b in runs if has_column_labels(table[a:b])]
    block_start = block[-1][0] if block else 0
    if block:
        hdr = list(range(*block[-1]))

    if _OPENING_RE.search(data[0]):
        return Judgement("cited row is an opening balance, not the balance of the period")
    segment = _segment_problem(table, layout, hdr, row_i, cell_i, ordinal, n_values)
    if segment is not None:
        return Judgement(segment)
    labels = _header_labels(table, layout, hdr, row_i, cell_i, ordinal, n_values)
    if any(_NOT_A_PERIOD_RE.search(text) for text in labels.covering):
        return Judgement("cited column is a change or comparison column, not a period")

    # Stacked period rows ("Three Months Ended ...") apply to every row below them.
    sections = [(r, parse_span(table[r][0])) for r in range(len(table)) if is_section_row(table[r])]
    own_section = next((sp for r, sp in reversed(sections) if block_start <= r < row_i), None)

    col_span = _column_span(labels)
    cited_date: PartialDate | None = None
    if len(col_span.dates) == 1:
        cited_date = col_span.dates[0]
    elif not col_span.dates and own_section is not None and len(own_section.dates) == 1:
        cited_date = own_section.dates[0]
    quarter_ok = False
    if cited_date is None and not col_span.dates and own_section is None:
        siblings = [
            quarter_label(
                " ".join(
                    _header_labels(
                        table, layout, hdr, row_i, vc, value_cells.index(vc), n_values
                    ).covering
                )
            )
            for vc in value_cells
        ]
        label = quarter_label(" ".join(labels.covering))
        if (
            label is not None
            and doc is not None
            and doc.known
            and doc.end is not None
            and doc.expected_months == 3
            and _fiscal_quarter_is_current(
                label, [s for s in siblings if s is not None], doc.end, doc.fiscal_year_end_month
            )
        ):
            cited_date = PartialDate(doc.end.year)
            col_span = Span(dates=(cited_date,), months=frozenset({3}))
            quarter_ok = True
    months = set(col_span.months)
    if own_section is not None:
        months |= own_section.months

    table_dates: list[PartialDate] = [d for _r, sp in sections for d in sp.dates]
    table_months: set[int] = set(months)
    if quarter_ok and cited_date is not None:
        table_dates.append(cited_date)
    for _r, sp in sections:
        table_months |= sp.months
    for a, b in [(0, header_rows), *runs]:
        text = " ".join(" ".join(table[r]) for r in range(a, b) if not is_section_row(table[r]))
        table_dates.extend(merge_compatible(parse_dates(text)))
        table_months |= parse_months(text)
    own_dated = _dated_cells(table, labels)
    for vc in value_cells:
        other_labels = _header_labels(
            table, layout, hdr, row_i, vc, value_cells.index(vc), n_values
        )
        other = _column_span(other_labels)
        table_dates.extend(other.dates)
        table_months |= other.months
        if vc != cell_i and own_dated and not _is_percent_column(table, other_labels, row_i, vc):
            other_dated = _dated_cells(table, other_labels)
            if (
                other_dated
                and other_dated != own_dated
                and _column_period(table, other_labels, other_dated)
                == _column_period(table, labels, own_dated)
            ):
                return Judgement("two columns carry the same period, so the cited one is ambiguous")

    # The caption only dates a table whose columns carry no dates of their own: a column with
    # no period beside columns that have one is not given the caption's.
    caption = _caption_span(page, layout)
    if cited_date is None and not col_span.dates and own_section is None and not table_dates:
        if len(caption.dates) == 1:
            cited_date = caption.dates[0]
        elif len(caption.dates) == n_values:
            cited_date = caption.dates[ordinal]
        if caption.dates:
            table_dates.extend(caption.dates)
    # How long the period is comes from the caption whenever the column does not say.
    table_months |= caption.months
    if not months:
        months |= caption.months

    if cited_date is None:
        if col_span.dates or table_dates:
            return Judgement("the period of the cited column cannot be determined")
        return Judgement("the table has no period header, its columns cannot be dated")

    own_text = " ".join(
        [*labels.covering, *([table[r][0] for r, _sp in sections if block_start <= r < row_i])]
    )
    own_dates = [*col_span.dates, *(own_section.dates if own_section is not None else ())]
    if (
        _PARTIAL_PERIOD_RE.search(own_text)
        and not quarter_ok
        and not any(d.is_full() for d in own_dates)
    ):
        return Judgement("cited column is a quarter or a running total without a full date")

    newest = max(table_dates, key=PartialDate.key)
    if _older(cited_date, newest):
        return Judgement(f"cited column is {cited_date}, most recent period is {newest}")
    if doc is not None and doc.known and doc.end is not None:
        if not cited_date.matches(doc.end):
            return Judgement(f"cited column is {cited_date}, the report period ends {doc.end}")
    elif page is not None:
        latest = _page_latest_year(page, [cited_date.year])
        if cited_date.year < latest:
            return Judgement(
                f"table period {cited_date.year} is not the most recent period on the page"
            )
    duration = _duration_problem(frozenset(months), table_months, doc)
    if duration is not None:
        return Judgement(duration)
    if doc is not None and doc.expected_months == 12 and 12 not in months:
        scope_text = " ".join([own_text, *labels.global_texts, _caption_text(page, layout)])
        if _QUARTER_RE.search(scope_text) or _PARTIAL_PERIOD_RE.search(scope_text):
            return Judgement("the table is quarterly while the report covers a year")
    return Judgement(None, CellRank(full_date=cited_date.is_full(), total_column=True))


def _fiscal_quarter_is_current(
    label: tuple[int, int],
    siblings: list[tuple[int, int]],
    period_end: date,
    year_end_month: int | None,
) -> bool:
    """Whether a quarter label ("Q3 FY26") names the quarter that ends the report.

    The fiscal year is named by the calendar year it ends in. The label is read only when the
    month the fiscal year ends in is known; otherwise it is not accepted. Every other quarter
    label of the table must end at or before the report date. A quarterly report never covers a
    fourth quarter.
    """
    quarter, year = label
    if quarter == 4 or year_end_month is None:
        return False
    if not ends_in(period_end, *fiscal_quarter_end(quarter, year, year_end_month)):
        return False
    return all(
        fiscal_quarter_end(q, y, year_end_month) <= (period_end.year, period_end.month)
        or ends_in(period_end, *fiscal_quarter_end(q, y, year_end_month))
        for q, y in siblings
    )
    candidates = [year_end_month] if year_end_month is not None else list(range(1, 13))
    for month in candidates:
        if not ends_in(period_end, *fiscal_quarter_end(quarter, year, month)):
            continue
        if all(
            fiscal_quarter_end(q, y, month) <= (period_end.year, period_end.month)
            or ends_in(period_end, *fiscal_quarter_end(q, y, month))
            for q, y in siblings
        ):
            return True
    return False


def _period_problem(
    table: list[list[str]],
    layout: TableLayout,
    row_i: int,
    cell_i: int,
    page: ParsedPage | None = None,
    doc: DocumentPeriod | None = None,
) -> str | None:
    """Return a mismatch description for the cited cell, or None when it is acceptable."""
    return _judge_cell(table, layout, row_i, cell_i, page, doc).problem


def _prose_judgement(page: ParsedPage, cited: list[int], doc: DocumentPeriod | None) -> Judgement:
    """A citation outside any table must sit next to a period phrase matching the report."""
    unusable = _unusable_period(doc)
    if unusable is not None:
        return Judgement(unusable)
    if doc is None or doc.end is None:
        if doc is not None and doc.periodic:
            return Judgement("the period end of the report could not be read to check this text")
        # Not a periodic report and no period on record: nothing to hold the text against.
        return Judgement()
    first = cited[0]
    texts = [token.text for token in page.tokens]
    # Text before a table does not speak for a sentence that follows it.
    table_end = max(
        (layout.end for layout in page.table_layouts or [] if layout.end <= first), default=0
    )
    before = " ".join(texts[max(0, first - _PROSE_BEFORE_TOKENS, table_end) : first])
    after = " ".join(texts[first : first + _PROSE_AFTER_TOKENS])
    # Only the sentence of the cited number speaks for it.
    ends = list(_SENTENCE_END_RE.finditer(before))
    if ends:
        before = before[ends[-1].end() :]
    end = _SENTENCE_END_RE.search(after)
    if end:
        after = after[: end.start() + 1]
    sentence = f"{before} {after}"
    if (
        len(_AMOUNT_RE.findall(sentence)) > 1
        and len({d.key() for _s, _e, d in scan_dates(sentence)}) > 1
    ):
        return Judgement("the sentence gives several amounts and several dates")
    full_before = [(s, e, d) for s, e, d in scan_dates(before) if d.is_full()]
    full_after = [(s, e, d) for s, e, d in scan_dates(after) if d.is_full()]
    if full_before:
        start, _end, found = full_before[-1]
        phrase = before[max(0, start - _PROSE_PHRASE_CHARS) : start]
    elif full_after:
        start, _end, found = full_after[0]
        phrase = after[max(0, start - _PROSE_PHRASE_CHARS) : start]
    else:
        return Judgement("a citation outside a table carries no period phrase")
    if not found.matches(doc.end):
        return Judgement(f"text cites a period ending {found}, the report period ends {doc.end}")
    months = parse_months(phrase)
    duration = _duration_problem(months, set(months), doc) if months else None
    if duration is not None:
        return Judgement(duration)
    return Judgement(None, CellRank(full_date=True, total_column=True))


def judge_citation(
    page: ParsedPage, token_ids: list[str], doc: DocumentPeriod | None = None
) -> Judgement:
    """Judge one citation of a period-sensitive field."""
    indexes = {token.token_id: i for i, token in enumerate(page.tokens)}
    cited = [indexes[t] for t in token_ids if t in indexes]
    if not cited:
        return Judgement()
    layouts = page.table_layouts
    if layouts is None:
        if page.tables:
            return Judgement()
        return _prose_judgement(page, cited, doc)
    located = _locate(page, cited)
    if located is not None:
        t, r, c = located
        return _judge_cell(page.tables[t], layouts[t], r, c, page, doc)
    numeric = [i for i in cited if _has_digit(page.tokens[i].text)] or cited
    if any(layout.start <= numeric[0] < layout.end for layout in layouts):
        return Judgement()
    return _prose_judgement(page, numeric, doc)


_BLOCK_HEADING_MAX_CHARS = 100


def _block_heading(row: list[str], *, colon: bool = False) -> str | None:
    """The label of a text-only row that names a block of rows, such as a segment.

    A heading that ends with a colon ("Net Sales:") only counts when ``colon`` is set; the
    colon is then dropped from the label.
    """
    if not row or any(cell.strip() for cell in row[1:]):
        return None
    label = " ".join(row[0].split())
    if label.endswith(":"):
        if not colon:
            return None
        label = label[:-1].rstrip()
    if (
        not label
        or len(label) > _BLOCK_HEADING_MAX_CHARS
        or _has_digit(label)
        or parse_dates(label)
        or _PERIODISH_RE.search(label)
        or is_scale_or_unit_note(label)
    ):
        return None
    return label


def text_only_heading(row: list[str]) -> str | None:
    """The label of a row that holds only words in its first cell (a block or section title).

    Unlike a segment block heading this may name a period length ("Year-over-year ..."); rows
    that name a date or a scale are not titles.
    """
    if not row or any(cell.strip() for cell in row[1:]):
        return None
    label = " ".join(row[0].split()).rstrip(":").strip()
    if (
        not _LETTERS_RE.search(label)
        or len(label) > _BLOCK_HEADING_MAX_CHARS
        or _has_digit(label)
        or parse_dates(label)
        or is_scale_or_unit_note(label)
    ):
        return None
    return label


@dataclass(slots=True)
class _Block:
    heading: str | None
    colon: bool
    keys: set[str] = field(default_factory=set)
    last_label: str = ""


def _row_key(label: str) -> str:
    return " ".join(label.lower().rstrip(":").split())


def segment_row_problem(page: ParsedPage, token_ids: list[str]) -> str | None:
    """Reject a consolidated-total citation that sits in a segment table or segment block.

    A table whose columns are segments is refused whole, its total column included: that
    column adds up the segments, which need not be the consolidated figure.

    Segment tables list the same line items (revenue, operating income) once per segment,
    each block opened by a text-only row naming the segment, and once more for the total. A
    cell of a block whose heading is not a total or consolidated heading belongs to one
    segment, whatever its row label says. Tables whose rows are not repeated per block are
    not segment tables and are left alone.

    A heading with a colon ("Net Sales:") whose block ends in a total or consolidated row
    names the measure the block breaks down, not a segment, so its rows are not segment rows.
    """
    layouts = page.table_layouts
    if layouts is None:
        return None
    indexes = {token.token_id: i for i, token in enumerate(page.tokens)}
    cited = [indexes[t] for t in token_ids if t in indexes]
    located = _locate(page, cited) if cited else None
    if located is None:
        return None
    t, row_i, _cell_i = located
    table = page.tables[t]
    if has_segment_columns(table):
        return "the table has segment columns, a consolidated total is not read from it"
    if row_i >= len(table) or _block_heading(table[row_i], colon=True) is not None:
        return None
    blocks: list[_Block] = [_Block(None, False)]
    row_block = 0
    for i, row in enumerate(table):
        heading = _block_heading(row, colon=True)
        if heading is not None:
            blocks.append(_Block(heading, " ".join(row[0].split()).endswith(":")))
            continue
        if row and row[0].strip() and any(_has_digit(cell) for cell in row[1:]):
            blocks[-1].keys.add(_row_key(row[0]))
            blocks[-1].last_label = row[0]
        if i == row_i:
            row_block = len(blocks) - 1
    block = blocks[row_block]
    heading = block.heading
    if heading is None or _TOTAL_LABEL_RE.search(heading):
        return None
    if block.colon and _TOTAL_LABEL_RE.search(block.last_label):
        return None
    label = _row_key(table[row_i][0])
    if sum(1 for other in blocks if label in other.keys) < 2:
        return None
    return f"cited cell is inside the segment block {heading!r}, not the consolidated total"


def apply_period_guard(
    parsed_doc: ParsedDocument,
    candidates: list[FieldCandidate],
    period_field_paths: Collection[str],
    *,
    doc_period: DocumentPeriod | None = None,
    total_field_paths: Collection[str] = (),
) -> tuple[list[FieldCandidate], list[RejectedField]]:
    """Reject candidates whose cited cell or sentence is not in the report period.

    ``doc_period`` carries the period end and form of the report; without it both are read
    from the cover page. ``total_field_paths`` lists fields that must be a consolidated total:
    a cell inside a named segment block of a table is rejected for them.
    """
    paths = set(period_field_paths)
    totals = set(total_field_paths)
    if not paths and not totals:
        return list(candidates), []
    pages = {page.page_num: page for page in parsed_doc.pages}
    period = doc_period if doc_period is not None else document_period(parsed_doc)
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
        ):
            problem = judge_citation(page, candidate.citation.token_ids, period).problem
        segment: str | None = None
        if (
            problem is None
            and candidate.field_path in totals
            and candidate.status == "extracted"
            and candidate.citation is not None
            and page is not None
        ):
            segment = segment_row_problem(page, candidate.citation.token_ids)
        if segment is not None:
            rejected.append(
                RejectedField(
                    field_path=candidate.field_path,
                    proposed_value=candidate.value,
                    proposed_citation=candidate.citation,
                    reason_code=ReasonCode.VALUE_MISMATCH,
                    reason_detail=f"Segment mismatch: {segment}",
                )
            )
        elif problem is None:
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
