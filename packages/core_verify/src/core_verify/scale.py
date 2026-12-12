"""Scale-declaration guard: reject scaled values whose scale is not declared near the citation."""

import re
from bisect import bisect_right
from collections.abc import Collection
from dataclasses import dataclass, field
from itertools import pairwise

from core_verify.labels import row_label
from core_verify.models import (
    FieldCandidate,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    RejectedField,
)
from core_verify.periods import locate_cell
from core_verify.prose import is_prose_citation, prose_scale_problem, token_indexes
from core_verify.scale_text import (
    explicit_units_declared,
    find_scale_mentions,
    has_unclassified_scale_word,
)

_TOKEN_REACH = 2
_NEARBY_TOKENS = 30
_MAX_CELL_GAP = 30
_LOOSE_SPAN_FACTOR = 3
_LOOSE_SPAN_SLACK = 40
_COUNT_ROW_RE = re.compile(r"\bshares?\b|\bper[\s-]share\b|\bunits?\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Declaration:
    """A scale declaration located by page and token index."""

    page_num: int
    first: int
    ids: frozenset[str]
    factor: int
    secondary: bool

    @property
    def position(self) -> tuple[int, int]:
        return (self.page_num, self.first)


@dataclass(slots=True)
class CitationScope:
    """Everything the guard knows about the scale evidence around one citation."""

    context: str = ""
    ambiguous: bool = False
    in_table: bool = False
    declarations: list[Declaration] = field(default_factory=list)
    cited_position: tuple[int, int] = (0, 0)
    window_text: str = ""
    count_row: bool = False
    unclassified: bool = False


def _declarations(page: ParsedPage, lo: int = 0, hi: int | None = None) -> list[Declaration]:
    """Scale declarations among ``page.tokens[lo:hi]`` using the shared recognizer."""
    tokens = page.tokens[lo:hi]
    if not tokens:
        return []
    starts: list[int] = []
    parts: list[str] = []
    cursor = 0
    for token in tokens:
        starts.append(cursor)
        parts.append(token.text)
        cursor += len(token.text) + 1
    text = " ".join(parts)
    found: list[Declaration] = []
    for mention in find_scale_mentions(text):
        first = bisect_right(starts, mention.start) - 1
        last = bisect_right(starts, mention.end - 1) - 1
        found.append(
            Declaration(
                page_num=page.page_num,
                first=lo + first,
                ids=frozenset(tokens[i].token_id for i in range(first, last + 1)),
                factor=mention.factor,
                secondary=mention.secondary,
            )
        )
    return found


def _context_of(page: ParsedPage, declarations: list[Declaration]) -> str:
    """Token-ID evidence around each declaration, not isolated words."""
    by_id = {token.token_id: i for i, token in enumerate(page.tokens)}
    selected: set[int] = set()
    for decl in declarations:
        indexes = [by_id[token_id] for token_id in decl.ids if token_id in by_id]
        selected.update(
            range(
                max(0, min(indexes) - _TOKEN_REACH),
                min(len(page.tokens), max(indexes) + _TOKEN_REACH + 1),
            )
        )
    return " ".join(f"[{page.tokens[i].token_id}]{page.tokens[i].text}" for i in sorted(selected))


def page_scale_context(page: ParsedPage) -> str:
    """Return token-ID evidence for explicit scale declarations, not isolated words."""
    return _context_of(page, _declarations(page))


def _continued_previous(parsed_doc: ParsedDocument, page_num: int) -> ParsedPage | None:
    pages = {page.page_num: page for page in parsed_doc.pages}
    previous = pages.get(page_num - 1)
    leading = " ".join(token.text for token in pages[page_num].tokens[:50]).casefold()
    if previous is not None and re.search(r"\bcontinued\b", leading):
        return previous
    return None


def applicable_scale_context(parsed_doc: ParsedDocument, page_num: int) -> str:
    """Find declarations on this page or the prior page for a marked continuation."""
    pages = {page.page_num: page for page in parsed_doc.pages}
    local = page_scale_context(pages[page_num])
    if local:
        return local
    previous = _continued_previous(parsed_doc, page_num)
    return page_scale_context(previous) if previous is not None else ""


def _applicable_declarations(parsed_doc: ParsedDocument, page_num: int) -> list[Declaration]:
    pages = {page.page_num: page for page in parsed_doc.pages}
    local = _declarations(pages[page_num])
    if local:
        return local
    previous = _continued_previous(parsed_doc, page_num)
    return _declarations(previous) if previous is not None else []


def _unique_anchor_ranges(page: ParsedPage) -> list[tuple[int, int]] | None:
    """Resolve tables to token ranges using cell texts that occur exactly once on the page."""
    positions: dict[str, list[int]] = {}
    for index, token in enumerate(page.tokens):
        positions.setdefault(token.text.casefold(), []).append(index)
    ranges: list[tuple[int, int]] = []
    for table in page.tables:
        anchors: list[int] = []
        for row in table:
            for cell in row:
                words = cell.casefold().split()
                if not words:
                    continue
                matches = [
                    start
                    for start in positions.get(words[0], [])
                    if [t.text.casefold() for t in page.tokens[start : start + len(words)]] == words
                ]
                if len(matches) != 1:
                    return None
                anchors.extend((matches[0], matches[0] + len(words) - 1))
        if not anchors:
            return None
        ranges.append((min(anchors), max(anchors)))
    ranges.sort()
    if any(left[1] >= right[0] for left, right in pairwise(ranges)):
        return None
    return ranges


def _sequential_ranges(page: ParsedPage) -> list[tuple[int, int]] | None:
    """Align table cells to tokens in reading order, for pages without recorded geometry.

    Every cell must be found, in row order, close to the previous one; the resulting range
    must not be much wider than the cells themselves. Anything else gives up (None).
    """
    texts = [token.text.casefold() for token in page.tokens]
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for table in page.tables:
        first: int | None = None
        previous_end = cursor - 1
        total_words = 0
        for row in table:
            for cell in row:
                words = cell.casefold().split()
                if not words:
                    continue
                total_words += len(words)
                limit = (
                    len(texts) if first is None else min(len(texts), previous_end + _MAX_CELL_GAP)
                )
                found = next(
                    (
                        start
                        for start in range(previous_end + 1, limit)
                        if texts[start : start + len(words)] == words
                    ),
                    None,
                )
                if found is None:
                    return None
                if first is None:
                    first = found
                previous_end = found + len(words) - 1
        if first is None:
            return None
        if previous_end - first + 1 > _LOOSE_SPAN_FACTOR * total_words + _LOOSE_SPAN_SLACK:
            return None
        ranges.append((first, previous_end))
        cursor = previous_end + 1
    return ranges


def table_token_ranges(page: ParsedPage) -> list[tuple[int, int]] | None:
    """Inclusive token ranges of the page's tables, ordered by position, or None.

    HTML pages carry exact spans recorded at parse time. Other pages are aligned from cell
    text: first through cells that occur once, then cell by cell in row order.
    """
    layouts = page.table_layouts
    if layouts is not None and len(layouts) == len(page.tables):
        return sorted(
            (layout.start, layout.end - 1) for layout in layouts if layout.end > layout.start
        )
    return _unique_anchor_ranges(page) or _sequential_ranges(page)


def _innermost(ranges: list[tuple[int, int]], cited: list[int]) -> int | None:
    containing = [
        i for i, (lo, hi) in enumerate(ranges) if all(lo <= index <= hi for index in cited)
    ]
    if not containing:
        return None
    widths = sorted((ranges[i][1] - ranges[i][0], i) for i in containing)
    if len(widths) > 1 and widths[0][0] == widths[1][0]:
        return None
    return widths[0][1]


def citation_scope(
    parsed_doc: ParsedDocument, page_num: int, token_ids: list[str]
) -> CitationScope:
    """Collect declarations that may govern the cited tokens, and whether scope is ambiguous."""
    pages = {page.page_num: page for page in parsed_doc.pages}
    page = pages[page_num]
    indexes = {token.token_id: index for index, token in enumerate(page.tokens)}
    cited = [indexes[token_id] for token_id in token_ids if token_id in indexes]
    cited_position = (page_num, min(cited) if cited else 0)
    local = page_scale_context(page)
    if not page.tables:
        declarations = _applicable_declarations(parsed_doc, page_num)
        return CitationScope(
            context=applicable_scale_context(parsed_doc, page_num),
            declarations=declarations,
            cited_position=cited_position,
        )

    def unresolved() -> CitationScope:
        return CitationScope(
            ambiguous=bool(local or applicable_scale_context(parsed_doc, page_num)),
            in_table=True,
            cited_position=cited_position,
        )

    ranges = table_token_ranges(page)
    if ranges is None or len(cited) != len(token_ids) or not cited:
        return unresolved()
    index = _innermost(ranges, cited)
    if index is None:
        return unresolved()

    table_start, table_end = ranges[index]
    start = max((hi + 1 for lo, hi in ranges if hi < table_start), default=0)
    end = table_end + 1
    window_declarations = _declarations(page, start, end)
    nearby_start = max(start, table_start - _NEARBY_TOKENS)
    nearby_text = " ".join(token.text for token in page.tokens[nearby_start:end])
    scope = CitationScope(
        in_table=True,
        declarations=window_declarations,
        cited_position=cited_position,
        window_text=nearby_text,
        count_row=_is_count_row(page, cited),
        unclassified=has_unclassified_scale_word(nearby_text),
    )
    if window_declarations:
        nearby = _declarations(page, nearby_start, end)
        if not nearby:
            scope.ambiguous = True
            return scope
        scope.context = _context_of(page, nearby)
        return scope
    if index == 0 and not any(hi < table_start for _lo, hi in ranges):
        previous = _continued_previous(parsed_doc, page_num)
        if previous is not None:
            if len(ranges) > 1:
                scope.ambiguous = bool(page_scale_context(previous))
                return scope
            previous_ranges = table_token_ranges(previous) if previous.tables else []
            if previous_ranges is None or len(previous_ranges) > 1:
                scope.ambiguous = True
                return scope
            if previous.tables:
                current_cells = _label_cells(page.tables[0])
                if not current_cells.intersection(_label_cells(previous.tables[0])):
                    scope.ambiguous = True
                    return scope
            scope.declarations = _declarations(previous)
            scope.context = page_scale_context(previous)
    return scope


def _is_count_row(page: ParsedPage, cited: list[int]) -> bool:
    """Whether the cited cell is on a row of share or unit counts, not of amounts."""
    located = locate_cell(page, cited)
    if located is None:
        return False
    t, row_i, cell_i = located
    label = row_label(page.tables[t], row_i, cell_i)
    return label is not None and bool(_COUNT_ROW_RE.search(label))


def _label_cells(table: list[list[str]]) -> set[str]:
    return {
        cell.casefold().strip() for row in table for cell in row if re.search(r"[a-zA-Z]", cell)
    }


def scale_context_for_citation(
    parsed_doc: ParsedDocument, page_num: int, token_ids: list[str]
) -> tuple[str, bool]:
    """Return applicable declarations and whether table scope is ambiguous for cited tokens."""
    scope = citation_scope(parsed_doc, page_num, token_ids)
    return scope.context, scope.ambiguous


def _nearest_primary(scope: CitationScope) -> Declaration | None:
    """The declaration that governs the cited row: the primary one, or on a count row the
    secondary one ("shares in thousands")."""
    preceding = [
        d
        for d in scope.declarations
        if d.secondary == scope.count_row and d.position < scope.cited_position
    ]
    return max(preceding, key=lambda d: d.position) if preceding else None


def _mixed_scales_unresolved(scope: CitationScope, scale_ids: set[str]) -> bool:
    """With several distinct scales in scope, only the nearest preceding declaration counts."""
    if len({d.factor for d in scope.declarations}) <= 1:
        return False
    nearest = _nearest_primary(scope)
    if nearest is None or not (scale_ids & nearest.ids):
        return True
    return any(d.ids & scale_ids for d in scope.declarations if d.factor != nearest.factor)


def _document_declares_scale(parsed_doc: ParsedDocument) -> bool:
    return any(page_scale_context(page) for page in parsed_doc.pages)


def apply_scale_guard(
    parsed_doc: ParsedDocument,
    candidates: list[FieldCandidate],
    scale_field_paths: Collection[str],
    prose_scaled_paths: Collection[str] = (),
) -> tuple[list[FieldCandidate], list[RejectedField]]:
    """Split candidates into safe ones and SCALE_UNVERIFIED rejections.

    ``scale_field_paths`` names the fields whose values may be scaled; the caller supplies
    it from its own field schema, so this module knows nothing about document types.

    A value is rejected when its scale is missing, ambiguous, outside its table, not the
    nearest preceding declaration among several distinct scales, or when it is read as
    unscaled from a table that has no declaration while the document declares scales elsewhere.

    ``prose_scaled_paths`` names scaled fields whose figures quoted from running text must be
    followed by a scale word ("$94.6 billion") that the candidate cites and uses; such a
    figure is judged on that alone, and a figure with no scale word is rejected.
    """
    scale_paths = set(scale_field_paths)
    prose_paths = set(prose_scaled_paths)
    if not scale_paths:
        return list(candidates), []
    pages = {page.page_num: page for page in parsed_doc.pages}
    declares_scale: bool | None = None
    safe: list[FieldCandidate] = []
    rejected: list[RejectedField] = []
    for candidate in candidates:
        page = pages.get(candidate.citation.page_num) if candidate.citation else None
        scope = (
            citation_scope(parsed_doc, page.page_num, candidate.citation.token_ids)
            if page is not None and candidate.citation is not None
            else CitationScope()
        )
        scale_ids = set(candidate.scale_citation.token_ids) if candidate.scale_citation else set()
        if (
            candidate.field_path in prose_paths
            and candidate.status == "extracted"
            and page is not None
            and candidate.citation is not None
        ):
            cited = token_indexes(page, candidate.citation.token_ids)
            if is_prose_citation(page, cited):
                prose_problem = prose_scale_problem(
                    page, cited, candidate.scale_factor, frozenset(scale_ids)
                )
                if prose_problem is None:
                    safe.append(candidate)
                else:
                    rejected.append(
                        RejectedField(
                            field_path=candidate.field_path,
                            proposed_value=candidate.value,
                            proposed_citation=candidate.citation,
                            reason_code=ReasonCode.SCALE_UNVERIFIED,
                            reason_detail=f"Prose scale: {prose_problem}",
                        )
                    )
                continue
        scale_citation_matches = candidate.scale_citation is not None and all(
            f"[{token_id}]" in scope.context for token_id in candidate.scale_citation.token_ids
        )
        unsafe = (
            scope.ambiguous
            or (scope.context and (candidate.scale_factor == 1 or not scale_citation_matches))
            or (candidate.scale_factor != 1 and not scale_citation_matches)
            or (candidate.scale_factor != 1 and _mixed_scales_unresolved(scope, scale_ids))
        )
        if (
            not unsafe
            and candidate.scale_factor == 1
            and scope.in_table
            and scope.unclassified
            and not explicit_units_declared(scope.window_text)
        ):
            # A scale word sits next to the table but no pattern could read it: the figures
            # may be scaled, so they are not taken as plain units.
            unsafe = True
        if (
            not unsafe
            and candidate.scale_factor == 1
            and scope.in_table
            and not scope.context
            and not explicit_units_declared(scope.window_text)
        ):
            if declares_scale is None:
                declares_scale = _document_declares_scale(parsed_doc)
            unsafe = declares_scale
        if candidate.field_path in scale_paths and candidate.status == "extracted" and unsafe:
            rejected.append(
                RejectedField(
                    field_path=candidate.field_path,
                    proposed_value=candidate.value,
                    proposed_citation=candidate.citation,
                    reason_code=ReasonCode.SCALE_UNVERIFIED,
                    reason_detail="Scale declaration is missing, ambiguous, or outside this table",
                )
            )
        else:
            safe.append(candidate)
    return safe, rejected
