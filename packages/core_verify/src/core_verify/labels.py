"""Row-label guard: a cited cell or sentence must be about the field it is cited for.

Period, scale and segment checks say where a number comes from, not what it is. A cell that
passes all of them can still sit on the row "Total cost of sales" while being cited as total
revenue. The caller therefore supplies, per field, patterns for the row label that names the
field and for the phrase that names it in running text, and a cited cell is accepted only on
a matching row. A bare "Total" or "Consolidated" row takes its meaning from the heading of its
block, or from the caption of its table. Fields that must be a consolidated total are not
read from a row labelled as a segment figure either.
"""

import re
import unicodedata
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import cache

from core_verify.models import (
    FieldCandidate,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    RejectedField,
    TableLayout,
)
from core_verify.period_dates import is_scale_or_unit_note, scan_dates
from core_verify.periods import column_header_texts, locate_cell, text_only_heading
from core_verify.prose import has_digit, is_prose_citation, sentence_parts, token_indexes

_CAPTION_TOKENS = 60
_LEAD_TOKENS = 14
_LEAD_WORDS = 3
_SENTENCE_END_RE = re.compile(r"[.!?]\s+(?=[A-Z])")
_BARE_TOTAL_RE = re.compile(
    r"^(?:total|totals|consolidated|consolidated total|total consolidated)$"
)
_SEGMENT_WORD_RE = re.compile(r"\bsegments?\b")
_LETTERS_RE = re.compile(r"[a-z]{3}")
_FOOTNOTE_RE = re.compile(
    r"\(\s*\d{1,2}\s*\)|\[\s*\d{1,2}\s*\]|\(\s*[a-z]\s*\)|\(\s*notes?\s*\d+[a-z]?\s*\)"
    r"|[*†‡]+",
    re.IGNORECASE,
)
_TOTAL_WORD_RE = re.compile(r"\b(?:total|consolidated)\b")
_LABEL_NOISE_RE = re.compile(r"[\s:]+")
_SUPERSCRIPT_RE = re.compile("[\u00b9\u00b2\u00b3\u2070-\u2079]+")
_ELIMINATION_RE = re.compile(r"\b(?:eliminations?|inter-?segment)\b")
_PROSE_COPULA_RE = re.compile(
    r"(?:was|were|is|are|of|totaled|totalled|totaling|totalling|amounted to|amounting to)"
)
# Words that make up the name of a reporting period ("the three months ended", "the fiscal year
# then ended"); the period clause of a sentence may hold nothing else.
_PERIOD_WORDS = (
    r"fiscal|financial|calendar|full|quarterly|quarters?|years?|months?|weeks?|days?|period|half"
    r"|first|second|third|fourth|three|six|nine|twelve|thirteen|fourteen|fifty-two|fifty-three"
    r"|twenty-six|thirty-nine|then|\d+(?:-(?:week|month|day))?|q[1-4]|fy\d*"
)
_PROSE_PERIOD_CLAUSE_RE = re.compile(
    rf"^(?:for|during)\s+the\s+(?:(?:{_PERIOD_WORDS})\s+){{0,8}}(?:ended|ending)\b"
)
_PROSE_PASSIVE_RE = re.compile(r"^(?:was|were|is|are|had been|has been|have been|being)\s+\w+")
_PROSE_SCALE_WORD_RE = re.compile(r"^(?:thousand|million|billion|trillion)s?[.,;:)]*$")
_PROSE_CHANGE_RE = re.compile(
    r"\b(?:increas\w*|decreas\w*|grew|grow\w*|declin\w*|rose|fell|up|down|by|change[sd]?"
    r"|higher|lower)\b"
)
_PROSE_QUALIFIER_SKIP = ("total", "net", "consolidated")
_DEFAULT_NEUTRAL_WORDS = ("the", "our", "its", "their", "a", "an", "and", "but", "while", "we")
_DEFAULT_AFTER_DENY = (
    r"^(?:from|per|lower|higher|less|more|greater|smaller|below|above|held|pledged|restricted"
    r"|deferred|expected|related|attributable|in\s+excess|over\s+the\s+term)\b",
)


@dataclass(frozen=True, slots=True)
class FieldLabels:
    """How a field is named in a document.

    ``row_patterns`` are regular expressions that must match a whole table row label (after
    it is lower-cased and stripped of footnote marks and colons); ``phrase_patterns`` are
    regular expressions that must occur in the sentence of a number quoted from running text
    and in the caption of a table whose bare total row is cited.
    """

    row_patterns: tuple[str, ...]
    phrase_patterns: tuple[str, ...] = ()
    # Words that, anywhere in the caption, the block heading or a column header of a cited
    # cell, mark it as not the whole figure (pro forma, adjusted, guarantor, ...).
    deny_patterns: tuple[str, ...] = ()
    # Words denied in column headers only when the table has more than one value column.
    deny_unless_sole_column: tuple[str, ...] = ()
    # A bare "Total" row is read from its caption only when the caption matches one of these
    # (it names the whole measure) and none of ``total_caption_deny``.
    whole_measure_patterns: tuple[str, ...] = ()
    total_caption_deny: tuple[str, ...] = ()
    # Headings (whole text, lower case) that are parts of a statement and not a block of
    # their own; any other heading above a consolidated total opens a block of something else.
    neutral_headings: tuple[str, ...] = ()
    # Words allowed right before the field name in running text, besides "total", "net" and
    # "consolidated" (articles, possessives); and patterns of what may not follow the amount.
    prose_neutral_words: tuple[str, ...] = ()
    prose_after_deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.row_patterns:
            raise ValueError("FieldLabels needs at least one row pattern")
        for pattern in (
            *self.row_patterns,
            *self.phrase_patterns,
            *self.deny_patterns,
            *self.deny_unless_sole_column,
            *self.whole_measure_patterns,
            *self.total_caption_deny,
            *self.neutral_headings,
            *self.prose_after_deny,
        ):
            re.compile(pattern)

    def denies(self, text: str, *, sole_column: bool = False) -> str | None:
        """The first denied word of ``text`` (a caption, heading or column header), or None."""
        plain = normalize_label(text)
        patterns = (
            self.deny_patterns
            if sole_column
            else (*self.deny_patterns, *self.deny_unless_sole_column)
        )
        for p in _compiled(tuple(patterns)):
            found = p.search(plain)
            if found:
                return found.group(0)
        return None

    def caption_denied(self, text: str) -> str | None:
        plain = normalize_label(text)
        for p in _compiled(self.total_caption_deny):
            found = p.search(plain)
            if found:
                return found.group(0)
        return None

    def names_whole_measure(self, caption: str) -> bool:
        """Whether a caption is nothing but the name of the whole measure (or the statement of it).

        Without a rule any caption that mentions the field counts."""
        if not self.whole_measure_patterns:
            return self.mentioned_in(caption)
        plain = normalize_label(re.sub(r"\([^)]*\)", " ", caption))
        return any(p.fullmatch(plain) for p in _compiled(self.whole_measure_patterns))

    def neutral_heading(self, heading: str) -> bool:
        plain = normalize_label(heading)
        return any(p.fullmatch(plain) for p in _compiled(self.neutral_headings))

    def matches_row(self, label: str) -> bool:
        """Whether a table row label (as printed) is a label of the field."""
        plain = normalize_label(label)
        return any(p.fullmatch(plain) for p in _compiled(self.row_patterns))

    def mentioned_in(self, text: str) -> bool:
        """Whether running text (as printed) names the field."""
        plain = normalize_label(text)
        return any(p.search(plain) for p in _compiled(self.phrase_patterns))

    def mentioned_before_end(self, text: str, max_words: int) -> bool:
        """Whether ``text`` ends with the name of the field and at most ``max_words`` words."""
        plain = normalize_label(text)
        return any(
            len(plain[m.end() :].split()) <= max_words
            for p in _compiled(self.phrase_patterns)
            for m in p.finditer(plain)
        )


@cache
def _compiled(patterns: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


def normalize_label(text: str) -> str:
    """Lower-case a row label without footnote marks, colons or repeated spaces."""
    plain = _SUPERSCRIPT_RE.sub(" ", text)
    plain = unicodedata.normalize("NFKC", plain).casefold()
    plain = _FOOTNOTE_RE.sub(" ", plain)
    return _LABEL_NOISE_RE.sub(" ", plain).strip()


def row_label(table: list[list[str]], row_i: int, cell_i: int) -> str | None:
    """The first cell of the row before ``cell_i`` that holds words, or None."""
    for text in table[row_i][:cell_i]:
        if _LETTERS_RE.search(normalize_label(text)) and not is_scale_or_unit_note(text):
            return text
    return None


def heading_above(table: list[list[str]], row_i: int) -> str | None:
    """The nearest text-only row above ``row_i`` that names a block of rows."""
    for r in range(row_i - 1, -1, -1):
        heading = text_only_heading(table[r])
        if heading is not None:
            return heading
    return None


def caption_of(page: ParsedPage, layout: TableLayout) -> str:
    """The last sentence of the text right above a table, up to the previous table."""
    previous_end = max(
        (other.end for other in page.table_layouts or [] if other.end <= layout.start), default=0
    )
    first = max(previous_end, layout.start - _CAPTION_TOKENS)
    text = " ".join(token.text for token in page.tokens[first : layout.start])
    ends = list(_SENTENCE_END_RE.finditer(text))
    return text[ends[-1].end() :] if ends else text


def _value_cells(row: list[str]) -> list[int]:
    return [i for i, text in enumerate(row) if i > 0 and has_digit(text)]


def _block_problems(
    table: list[list[str]], row_i: int, cell_i: int, label: str, labels: FieldLabels
) -> str | None:
    """Why a row of a total field belongs to a block of something else, or None.

    A row under a heading that is neither the measure nor a part of the statement is a row of
    whatever the heading names; a label that is printed more than once with different values
    is a per-block figure, unless it is explicitly a total outside any block, or follows the
    eliminations that turn the blocks into the consolidated figure.
    """
    heading = heading_above(table, row_i)
    plain = normalize_label(label)
    explicit_total = bool(_TOTAL_WORD_RE.search(plain))
    if heading is not None and labels.neutral_headings:
        named = normalize_label(heading)
        if (
            not _TOTAL_WORD_RE.search(named)
            and not labels.matches_row(named)
            and not labels.neutral_heading(heading)
        ):
            return f"the row sits in the block {heading!r}, not the consolidated figure"
    same = [
        r
        for r, row in enumerate(table)
        if row
        and row[0].strip()
        and normalize_label(row[0]) == plain
        and cell_i < len(row)
        and has_digit(row[cell_i])
    ]
    if len(same) < 2:
        return None
    values = {" ".join(table[r][cell_i].split()) for r in same}
    if len(values) < 2:
        return None
    after_eliminations = any(
        _ELIMINATION_RE.search(normalize_label(table[r][0])) for r in range(row_i) if table[r]
    )
    if after_eliminations or (explicit_total and heading is None):
        return None
    return f"{label!r} is printed more than once with different values; this is not the total"


def cell_label_problem(
    page: ParsedPage,
    t: int,
    row_i: int,
    cell_i: int,
    labels: FieldLabels,
    *,
    total: bool,
) -> str | None:
    """Why the row of cell (``t``, ``row_i``, ``cell_i``) is not a row of the field, or None."""
    table = page.tables[t]
    layouts = page.table_layouts
    assert layouts is not None
    label = row_label(table, row_i, cell_i)
    if label is None:
        return "the cited row has no label"
    plain = normalize_label(label)
    if total and _SEGMENT_WORD_RE.search(plain):
        return f"row {label!r} is a segment figure, not a consolidated total"
    caption_text = caption_of(page, layouts[t])
    heading = heading_above(table, row_i)
    headers, n_values = column_header_texts(table, layouts[t], row_i, cell_i)
    for where, text in (
        ("caption", caption_text),
        ("heading", heading or ""),
        *(("column header", h) for h in headers),
    ):
        denied = labels.denies(text, sole_column=where != "column header" or n_values <= 1)
        if denied is not None:
            return f"the {where} says {denied!r}, so this is not the reported figure"
    if labels.matches_row(plain):
        if total:
            return _block_problems(table, row_i, cell_i, label, labels)
        return None
    if not _BARE_TOTAL_RE.fullmatch(plain):
        return f"row label {label!r} does not name the field"
    if heading is not None:
        named = normalize_label(heading)
        if total and _SEGMENT_WORD_RE.search(named):
            return f"{label!r} totals segments under {heading!r}, not the consolidated figure"
        if labels.matches_row(named):
            same_heading = [
                r
                for r, row in enumerate(table)
                if row
                and _BARE_TOTAL_RE.fullmatch(normalize_label(row[0]))
                and (h := heading_above(table, r)) is not None
                and normalize_label(h) == named
            ]
            if len(same_heading) > 1:
                return f"{label!r} appears under {heading!r} more than once"
            return None
        return f"{label!r} sits under {heading!r}, which does not name the field"
    caption = normalize_label(caption_text)
    if total and _SEGMENT_WORD_RE.search(caption):
        return f"{label!r} totals segments, not the consolidated figure"
    bare = [
        r
        for r, row in enumerate(table)
        if row and _BARE_TOTAL_RE.fullmatch(normalize_label(row[0])) and _value_cells(row)
    ]
    if len(bare) > 1:
        return f"{label!r} is not the only total of its table"
    denied = labels.caption_denied(caption_text)
    if denied is not None:
        return f"{label!r} is read from a caption that says {denied!r}"
    if labels.phrase_patterns and labels.names_whole_measure(caption_text):
        return None
    return f"{label!r} has no heading or caption that names the whole field"


_PROSE_TAIL_TOKENS = 60
_PROSE_ASOF_RE = re.compile(r"\b(?:as of|as at|at|on)\s*$")


def _prose_tail(page: ParsedPage, last: int) -> str:
    """The rest of the sentence after the amount at token ``last``, as printed."""
    texts = [t.text for t in page.tokens[last + 1 : last + 1 + _PROSE_TAIL_TOKENS]]
    tail = " ".join(texts)
    end = _SENTENCE_END_RE.search(tail)
    if end:
        tail = tail[: end.start() + 1]
    return tail.strip().rstrip(".!?").strip()


def _strip_dated_clauses(tail: str) -> str:
    """Take the period the amount is stated for and any "as of <date>" out of a tail."""
    text = " ".join(unicodedata.normalize("NFKC", tail).casefold().split()).lstrip(" ,;:")
    clause = _PROSE_PERIOD_CLAUSE_RE.match(text)
    if clause is not None:
        dates = [d for d in scan_dates(text) if d[0] >= clause.end()]
        if dates:
            text = text[dates[0][1] :]
    while True:
        for start, end, _ in scan_dates(text):
            lead = _PROSE_ASOF_RE.search(text[:start])
            if lead is not None:
                text = f"{text[: lead.start()]} {text[end:]}"
                break
        else:
            return " ".join(text.split()).strip(" ,;:")


class ScopeProblem(str):
    """A problem found in what follows an amount: the sentence limits it to part of the whole."""


_TAIL_CLAUSE_END_RE = re.compile(r",|;|\(|\bdriven\b|\bwhich\b|\bprimarily\b|\bdue to\b")
_TAIL_SCOPING_RE = re.compile(
    r"^(?:(?:was |were |is |are )?(?:generated|held|earned|derived)"
    r"|in|from|for|within|across|at|by|attributable|related"
    r"|of which|of whom|excluding|excluded|except|other than|on an? [\w -]{0,40}?basis|only|alone"
    r"|limited to|relating)\b"
)
_TAIL_COMPARISON_RE = re.compile(
    r"^(?:compared|up from|down from|versus|vs\.?|as compared|an increase|a decrease)\b"
)
_TAIL_PLAIN_RE = re.compile(
    r"^(?:in (?:line with|accordance with|total|the aggregate|aggregate)|for the (?:full )?year)\b"
)
# A statement about the whole entity that begins like a scope ("from continuing operations").
_TAIL_WHOLE_RE = re.compile(
    r"^(?:from (?:(?:our|its|the group'?s?|the entity'?s?) )?"
    r"(?:continuing |consolidated |total |combined )?operations"
    r"|on an? (?:consolidated|gaap|u\.s\. gaap|ifrs|reported|total|combined|worldwide|global"
    r"|gaap and ifrs|reported gaap) basis"
    r"|in the aggregate|on an? (?:full[- ]year|year[- ]over[- ]year) basis)$"
)
_TAIL_PERIOD_FILLER = frozenset(
    {
        *("in", "for", "at", "by", "within", "the", "year", "ended", "period", "of", "and"),
        *("from", "than", "over", "to", "ago", "last", "prior", "previous", "current"),
        *("corresponding", "comparable", "preceding", "respectively", "ending", "then", "a"),
        *("fiscal", "financial", "calendar", "full", "years"),
        *("thirteen", "twelve", "fifty-two", "fifty-three", "three", "six", "nine"),
        *("thousand", "million", "billion", "trillion", "millions", "billions", "thousands"),
    }
)
# A part of a year (quarter, half, month, week, day, "same period") is a scope of its own. It is
# filler only as part of a whole period: "... of (fiscal) year / 2025", "... last year", or, in a
# clause that opens like a period clause ("for the ..."), "... ended <date>".
_TAIL_SUB_UNIT = r"(?:quarters?|quarterly|halves|half|months?|weeks?|days?|same period|q[1-4])"
_TAIL_SUB_LEAD = r"(?:[\w$%.-]+\s+){0,3}?"
# A year written as a date in the tail has already been taken out of it, so "of 2025" may be left
# as a bare "of" at its end.
_TAIL_SUB_OF_YEAR_RE = re.compile(
    rf"\b{_TAIL_SUB_LEAD}{_TAIL_SUB_UNIT}\s+(?:"
    r"of(?:(?=\s*$)|\s+(?:the\s+)?(?:(?:fiscal|financial|calendar|last|prior|previous)\s+)?"
    r"(?:year\b|fiscal\b|financial\b|calendar\b|fy\d{2,4}|(?:19|20)\d{2}))"
    r"|(?:last|prior|previous)\s+year)\b"
)
# A part of a year said to belong to a year that has ended on a date ("the fourth quarter of the
# year ended <date>") is a part, not the whole year.
_TAIL_SUB_OF_ENDED_YEAR_RE = re.compile(
    rf"\b{_TAIL_SUB_LEAD}{_TAIL_SUB_UNIT}\s+of\s+(?:the\s+)?(?:(?:fiscal|financial|calendar)\s+)?"
    r"years?\s+(?:ended|ending)\b"
)
_TAIL_SUB_ENDED_RE = re.compile(rf"\b{_TAIL_SUB_LEAD}{_TAIL_SUB_UNIT}\s+(?:ended|ending)\b")
_TAIL_NUMBER_RE = re.compile(r"^[$\u20ac\u00a3]?\(?\d[\d,.]*\)?%?$|^fy\d{2,4}$")
# Words that name a part of the reporting entity, wherever they stand in the tail.
_TAIL_PART_RE = re.compile(
    r"segments?\b|subsidiar|\bdivisions?\b|\bregions?\b|geograph"
    r"|\bcontribut\w*\s+(?:about |approximately |roughly )?[$\u20ac\u00a3]?\d"
)
# "(see Note 3 for revenue by segment)" points elsewhere; it does not limit the amount.
_TAIL_CROSS_REFERENCE_RE = re.compile(r"\((?:see|refer to|for (?:more|further|additional))[^)]*\)")
# "which includes revenue from our subsidiaries" says the amount is the sum of them all.
_TAIL_WHOLE_SUBSIDIARIES_RE = re.compile(
    r"\b(?:which |that )?(?:includes?|including|consolidates?)\b[^,;()]{0,40}?"
    r"\b(?:our|its|all|the group'?s?)\s+(?:consolidated\s+)?subsidiaries\b"
)


def _first_clause(rest: str) -> str:
    """The text of a tail up to its first comma, semicolon, bracket or explaining phrase."""
    end = _TAIL_CLAUSE_END_RE.search(rest)
    return (rest[: end.start()] if end else rest).strip(" ,;:")


def _tail_scope_problem(rest: str) -> str | None:
    """Why the first clause of a tail narrows the amount to a part, or None."""
    dateless = rest
    for start, end, _ in reversed(scan_dates(rest)):
        dateless = f"{dateless[:start]} {dateless[end:]}"
    plain = " ".join(dateless.split()).strip(" ,;:")
    clause = plain if re.match(r"of (?:which|whom)\b", plain) else _first_clause(plain)
    if not clause or not _TAIL_SCOPING_RE.match(clause):
        return None
    if _TAIL_COMPARISON_RE.match(clause) or _TAIL_PLAIN_RE.match(clause):
        return None
    if _TAIL_WHOLE_RE.match(clause):
        return None
    if _TAIL_SUB_OF_ENDED_YEAR_RE.search(clause):
        return f"the amount is limited by {clause!r} after it"
    whole = _TAIL_SUB_OF_YEAR_RE.sub(" ", clause)
    if _PROSE_PERIOD_CLAUSE_RE.match(clause):
        whole = _TAIL_SUB_ENDED_RE.sub(" ", whole)
    if all(_is_period_word(word) for word in whole.split()):
        return None
    return f"the amount is limited by {clause!r} after it"


def _is_period_word(word: str) -> bool:
    plain = word.strip(".,;:()")
    return not plain or plain in _TAIL_PERIOD_FILLER or bool(_TAIL_NUMBER_RE.match(plain))


_TAIL_OTHER_PERIOD_RE = re.compile(
    r"\b(?:for|in|during)\s+(?:the\s+)?(?:(?:fiscal|financial|calendar)\s+)?(?:years?\s+)?(?:19|20)\d{2}\b"
)


def _other_period(tail: str, rest: str) -> str | None:
    """Why a second period after the period the amount is stated for limits it, or None."""
    text = " ".join(unicodedata.normalize("NFKC", tail).casefold().split()).lstrip(" ,;:")
    if _PROSE_PERIOD_CLAUSE_RE.match(text) is None:
        return None
    found = _TAIL_OTHER_PERIOD_RE.match(rest)
    return None if found is None else f"the amount is limited by {found.group(0)!r} after it"


def _tail_part_problem(rest: str) -> str | None:
    """Why the tail names a part of the entity anywhere in it, in brackets or after a dash too."""
    text = _TAIL_CROSS_REFERENCE_RE.sub(" ", _TAIL_WHOLE_SUBSIDIARIES_RE.sub(" ", rest))
    found = _TAIL_PART_RE.search(text)
    if found is None:
        return None
    return f"the amount is limited by {found.group(0).strip()!r} named after it"


def prose_tail_problem(sentence: str, tail: str, labels: FieldLabels) -> str | None:
    """Why what follows an amount in its sentence limits it to part of the whole, or None."""
    denied = labels.denies(sentence)
    if denied is not None:
        return f"the sentence says {denied!r}, so this is not the reported figure"
    rest = _strip_dated_clauses(tail)
    scoped = _tail_scope_problem(rest) or _tail_part_problem(rest) or _other_period(tail, rest)
    return ScopeProblem(scoped) if scoped is not None else None


def _words_before_phrase_ok(before: str, neutral: set[str]) -> bool:
    """Whether nothing but a plain lead-in stands before the field name in a sentence."""
    words = before.split()
    while words and words[-1].strip(",;:") in _PROSE_QUALIFIER_SKIP:
        words.pop()
    if not words:
        return True
    last = words[-1]
    return last[-1] in ",;:(" or has_digit(last) or last in neutral


def prose_label_problem(page: ParsedPage, cited: list[int], labels: FieldLabels) -> str | None:
    """Why a number in running text is not the field it follows, or None.

    The number must come straight after the name of the field (with "total", "net" or
    "consolidated" in front of it and only a verb of being between): "Revenues were $5
    million". A name qualified by other words, a change or comparison, or an amount that is
    then said to be set aside or held is something else.
    """
    numeric = [i for i in cited if has_digit(page.tokens[i].text)]
    if not labels.phrase_patterns:
        return None
    first = numeric[0]
    before_text, _ = sentence_parts(page, first)
    lead = " ".join(unicodedata.normalize("NFKC", before_text).casefold().split())
    lead = lead.removesuffix("$").strip()
    found = [m for p in _compiled(labels.phrase_patterns) for m in p.finditer(lead)]
    if not found:
        return "the number is not introduced by the name of the field"
    match = max(found, key=lambda m: m.end())
    between = lead[match.end() :].strip()
    clause = _PROSE_PERIOD_CLAUSE_RE.match(between)
    if clause is not None:
        dates = [d for d in scan_dates(between) if d[0] >= clause.end()]
        if dates:
            between = between[dates[0][1] :].strip(" ,")
    if not _PROSE_COPULA_RE.fullmatch(between):
        return "the number does not follow the name of the field directly"
    if _PROSE_CHANGE_RE.search(lead):
        return "the sentence describes a change, not the amount"
    neutral = {*_DEFAULT_NEUTRAL_WORDS, *(w.casefold() for w in labels.prose_neutral_words)}
    if not _words_before_phrase_ok(lead[: match.start()].strip(), neutral):
        return "the name of the field is qualified by other words"
    last = max(numeric)
    scale_i = last + 1
    if scale_i < len(page.tokens) and _PROSE_SCALE_WORD_RE.match(
        page.tokens[scale_i].text.casefold()
    ):
        last = scale_i
    after = " ".join(t.text.casefold() for t in page.tokens[last + 1 : last + 6]).lstrip(",;: ")
    deny = (*_DEFAULT_AFTER_DENY, *labels.prose_after_deny)
    if between == "of" and _PROSE_PASSIVE_RE.match(after):
        return "the amount is said to have been set aside or held, not reported"
    if any(re.match(pattern, after) for pattern in deny):
        return "the amount is qualified by what follows it"
    amount = " ".join(page.tokens[i].text for i in range(first, last + 1))
    tail = _prose_tail(page, last)
    return prose_tail_problem(f"{before_text} {amount} {tail}", tail, labels)


def line_label_problem(page: ParsedPage, cited: list[int], labels: FieldLabels) -> str | None:
    """Why a number on a page without table geometry is not on a line of the field, or None.

    Such a page keeps its rows as lines of words, so the name of the field may stand a few
    words before the number; it must still be unqualified.
    """
    numeric = [i for i in cited if has_digit(page.tokens[i].text)]
    if not labels.phrase_patterns:
        return None
    first = numeric[0]
    lead = " ".join(token.text for token in page.tokens[max(0, first - _LEAD_TOKENS) : first])
    if not labels.mentioned_before_end(lead, _LEAD_WORDS):
        return "the number is not introduced by the name of the field"
    plain = " ".join(unicodedata.normalize("NFKC", lead).casefold().split())
    found = [m for p in _compiled(labels.phrase_patterns) for m in p.finditer(plain)]
    match = max(found, key=lambda m: m.end())
    denied = labels.denies(plain[max(0, match.start() - 40) : match.end()])
    if denied is not None:
        return f"the line says {denied!r}, so this is not the reported figure"
    return None


def citation_label_problem(
    page: ParsedPage,
    token_ids: list[str],
    labels: FieldLabels,
    *,
    total: bool,
) -> str | None:
    """Judge one citation of a labelled field against its row label or sentence."""
    cited = token_indexes(page, token_ids)
    if not cited or not any(has_digit(page.tokens[i].text) for i in cited):
        return None
    layouts = page.table_layouts
    if layouts is None:
        if page.tables:
            return None
        return line_label_problem(page, cited, labels)
    located = locate_cell(page, cited)
    if located is not None:
        t, row_i, cell_i = located
        return cell_label_problem(page, t, row_i, cell_i, labels, total=total)
    if is_prose_citation(page, cited):
        return prose_label_problem(page, cited, labels)
    return None


def apply_label_guard(
    parsed_doc: ParsedDocument,
    candidates: list[FieldCandidate],
    field_labels: Mapping[str, FieldLabels],
    total_field_paths: Collection[str] = (),
) -> tuple[list[FieldCandidate], list[RejectedField]]:
    """Reject candidates whose cited row or sentence does not name their field."""
    if not field_labels:
        return list(candidates), []
    pages = {page.page_num: page for page in parsed_doc.pages}
    totals = set(total_field_paths)
    safe: list[FieldCandidate] = []
    rejected: list[RejectedField] = []
    for candidate in candidates:
        labels = field_labels.get(candidate.field_path)
        page = pages.get(candidate.citation.page_num) if candidate.citation else None
        problem: str | None = None
        if (
            labels is not None
            and candidate.status == "extracted"
            and candidate.citation is not None
            and page is not None
        ):
            problem = citation_label_problem(
                page,
                candidate.citation.token_ids,
                labels,
                total=candidate.field_path in totals,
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
                    reason_detail=(
                        f"Scope mismatch: {problem}"
                        if isinstance(problem, ScopeProblem)
                        else f"Label mismatch: {problem}"
                    ),
                )
            )
    return safe, rejected
