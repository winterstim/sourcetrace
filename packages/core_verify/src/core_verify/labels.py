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
from core_verify.period_dates import is_scale_or_unit_note
from core_verify.periods import locate_cell, text_only_heading
from core_verify.prose import has_digit, is_prose_citation, token_indexes

_CAPTION_TOKENS = 60
_LEAD_TOKENS = 14
_LEAD_WORDS = 3
_SENTENCE_END_RE = re.compile(r"[.!?]\s+(?=[A-Z])")
_BARE_TOTAL_RE = re.compile(
    r"^(?:total|totals|consolidated|consolidated total|total consolidated)$"
)
_SEGMENT_WORD_RE = re.compile(r"\bsegments?\b")
_LETTERS_RE = re.compile(r"[a-z]{3}")
_FOOTNOTE_RE = re.compile(r"\(\s*\d{1,2}\s*\)|\[\s*\d{1,2}\s*\]|[*†‡]+")
_LABEL_NOISE_RE = re.compile(r"[\s:]+")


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

    def __post_init__(self) -> None:
        if not self.row_patterns:
            raise ValueError("FieldLabels needs at least one row pattern")
        for pattern in (*self.row_patterns, *self.phrase_patterns):
            re.compile(pattern)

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
    plain = unicodedata.normalize("NFKC", text).casefold()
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
    if labels.matches_row(plain):
        return None
    if not _BARE_TOTAL_RE.fullmatch(plain):
        return f"row label {label!r} does not name the field"
    heading = heading_above(table, row_i)
    if heading is not None:
        named = normalize_label(heading)
        if total and _SEGMENT_WORD_RE.search(named):
            return f"{label!r} totals segments under {heading!r}, not the consolidated figure"
        if labels.matches_row(named):
            return None
        return f"{label!r} sits under {heading!r}, which does not name the field"
    caption = normalize_label(caption_of(page, layouts[t]))
    if total and _SEGMENT_WORD_RE.search(caption):
        return f"{label!r} totals segments, not the consolidated figure"
    if labels.phrase_patterns and labels.mentioned_in(caption):
        return None
    return f"{label!r} has no heading or caption that names the field"


def prose_label_problem(page: ParsedPage, cited: list[int], labels: FieldLabels) -> str | None:
    """Why a number in running text is not about the field, or None."""
    numeric = [i for i in cited if has_digit(page.tokens[i].text)]
    if not labels.phrase_patterns:
        return None
    first = numeric[0]
    lead = " ".join(token.text for token in page.tokens[max(0, first - _LEAD_TOKENS) : first])
    if labels.mentioned_before_end(lead, _LEAD_WORDS):
        return None
    return "the number is not introduced by the name of the field"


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
        return prose_label_problem(page, cited, labels)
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
                    reason_detail=f"Label mismatch: {problem}",
                )
            )
    return safe, rejected
