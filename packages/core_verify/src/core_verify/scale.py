"""Scale-declaration guard: reject scaled values whose scale is not declared near the citation."""

import re
from collections.abc import Collection
from itertools import pairwise

from core_verify.models import (
    FieldCandidate,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    RejectedField,
)


def page_scale_context(page: ParsedPage) -> str:
    """Return token-ID evidence for explicit scale declarations, not isolated words."""
    tokens = page.tokens
    selected: set[int] = set()
    for index, token in enumerate(tokens):
        word = token.text.strip("()[],:;$").casefold()
        previous_index = index - 1
        while previous_index >= 0 and tokens[previous_index].text.strip("()[],:;").casefold() in {
            "$",
            "£",
            "€",
            "usd",
            "eur",
            "gbp",
            "us$",
        }:
            previous_index -= 1
        previous = (
            tokens[previous_index].text.strip("()[],:;$").casefold() if previous_index >= 0 else ""
        )
        following = (
            tokens[index + 1].text.strip("()[],:;$").casefold() if index + 1 < len(tokens) else ""
        )
        after_following = (
            tokens[index + 2].text.strip("()[],:;$").casefold() if index + 2 < len(tokens) else ""
        )
        scale = word in {"thousand", "thousands", "million", "millions", "billion", "billions"}
        if (
            scale
            and previous == "in"
            and (following != "of" or after_following in {"dollars", "euros", "pounds"})
        ):
            selected.update(range(max(0, index - 3), min(len(tokens), index + 3)))
        elif re.fullmatch(r"['\u2019$]000s?", token.text.strip("()[],:;"), re.IGNORECASE):
            selected.update(range(max(0, index - 2), min(len(tokens), index + 2)))
    return " ".join(f"[{tokens[i].token_id}]{tokens[i].text}" for i in sorted(selected))


def applicable_scale_context(parsed_doc: ParsedDocument, page_num: int) -> str:
    """Find declarations on this page or the prior page for a marked continuation."""
    pages = {page.page_num: page for page in parsed_doc.pages}
    page = pages[page_num]
    local = page_scale_context(page)
    if local:
        return local
    leading = " ".join(token.text for token in page.tokens[:50]).casefold()
    previous = pages.get(page_num - 1)
    if previous is not None and re.search(r"\bcontinued\b", leading):
        return page_scale_context(previous)
    return ""


def _table_token_ranges(page: ParsedPage) -> list[tuple[int, int]] | None:
    """Resolve tables to distinct token ranges using unambiguous cell text anchors."""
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


def scale_context_for_citation(
    parsed_doc: ParsedDocument, page_num: int, token_ids: list[str]
) -> tuple[str, bool]:
    """Return applicable declarations and whether table scope is ambiguous for cited tokens."""
    pages = {page.page_num: page for page in parsed_doc.pages}
    page = pages[page_num]
    local = page_scale_context(page)
    if not page.tables:
        return applicable_scale_context(parsed_doc, page_num), False

    ranges = _table_token_ranges(page)
    indexes = {token.token_id: index for index, token in enumerate(page.tokens)}
    cited = [indexes[token_id] for token_id in token_ids if token_id in indexes]
    if ranges is None or len(cited) != len(token_ids) or not cited:
        return "", bool(local or applicable_scale_context(parsed_doc, page_num))
    matched = [
        i for i, (start, end) in enumerate(ranges) if all(start <= index <= end for index in cited)
    ]
    if len(matched) != 1:
        return "", bool(local or applicable_scale_context(parsed_doc, page_num))

    index = matched[0]
    start = ranges[index - 1][1] + 1 if index else 0
    end = ranges[index][1] + 1
    context = page_scale_context(page.model_copy(update={"tokens": page.tokens[start:end]}))
    if context:
        nearby_start = max(start, ranges[index][0] - 30)
        nearby = page_scale_context(
            page.model_copy(update={"tokens": page.tokens[nearby_start:end]})
        )
        if not nearby:
            return "", True
        return nearby, False
    if index == 0:
        previous = pages.get(page_num - 1)
        leading = " ".join(token.text for token in page.tokens[:50]).casefold()
        if previous is not None and re.search(r"\bcontinued\b", leading):
            if len(ranges) > 1:
                return "", bool(page_scale_context(previous))
            previous_ranges = _table_token_ranges(previous) if previous.tables else []
            if previous_ranges is None or len(previous_ranges) > 1:
                return "", True
            if previous.tables:
                current_cells = {
                    cell.casefold().strip()
                    for row in page.tables[0]
                    for cell in row
                    if re.search(r"[a-zA-Z]", cell)
                }
                previous_cells = {
                    cell.casefold().strip()
                    for row in previous.tables[0]
                    for cell in row
                    if re.search(r"[a-zA-Z]", cell)
                }
                if not current_cells.intersection(previous_cells):
                    return "", True
            return page_scale_context(previous), False
    return "", False


def apply_scale_guard(
    parsed_doc: ParsedDocument,
    candidates: list[FieldCandidate],
    scale_field_paths: Collection[str],
) -> tuple[list[FieldCandidate], list[RejectedField]]:
    """Split candidates into safe ones and SCALE_UNVERIFIED rejections.

    ``scale_field_paths`` names the fields whose values may be scaled; the caller supplies
    it from its own field schema, so this module knows nothing about document types.
    """
    scale_paths = set(scale_field_paths)
    if not scale_paths:
        return list(candidates), []
    pages = {page.page_num: page for page in parsed_doc.pages}
    safe: list[FieldCandidate] = []
    rejected: list[RejectedField] = []
    for candidate in candidates:
        page = pages.get(candidate.citation.page_num) if candidate.citation else None
        context, ambiguous = (
            scale_context_for_citation(parsed_doc, page.page_num, candidate.citation.token_ids)
            if page is not None and candidate.citation is not None
            else ("", False)
        )
        scale_citation_matches = candidate.scale_citation is not None and all(
            f"[{token_id}]" in context for token_id in candidate.scale_citation.token_ids
        )
        if (
            candidate.field_path in scale_paths
            and candidate.status == "extracted"
            and (
                ambiguous
                or (context and (candidate.scale_factor == 1 or not scale_citation_matches))
                or (candidate.scale_factor != 1 and not scale_citation_matches)
            )
        ):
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
