"""Chunk planning and deterministic merging for extraction over selected pages."""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from core_verify import (
    NormalizedNumeric,
    ParsedDocument,
    ReasonCode,
    RejectedField,
    TokenCitation,
    VerifiedField,
    format_page_tokens,
)
from extract.models import reason_priority
from extract.page_select import PageScore
from extract.prompts import _format_page_tables

_PAGE_OVERHEAD_CHARS = 200
_HEADER_RESERVE_CHARS = 1_000


@dataclass(frozen=True, slots=True)
class PageChunk:
    """A bounded group of pages sent in one request."""

    index: int
    page_nums: tuple[int, ...]
    score: float


@dataclass(frozen=True, slots=True)
class ChunkResult:
    """Verified and rejected candidates produced by one chunk request."""

    chunk_index: int
    verified: tuple[VerifiedField, ...]
    rejected: tuple[RejectedField, ...]


def estimate_page_chars(parsed_doc: ParsedDocument, page_num: int) -> int:
    """Estimate the prompt size of one page without building the prompt."""
    page = next(p for p in parsed_doc.pages if p.page_num == page_num)
    return len(format_page_tokens(page)) + len(_format_page_tables(page)) + _PAGE_OVERHEAD_CHARS


def estimate_document_chars(parsed_doc: ParsedDocument) -> int:
    """Estimate the prompt size of every page of a document."""
    return sum(estimate_page_chars(parsed_doc, page.page_num) for page in parsed_doc.pages)


def plan_chunks(
    parsed_doc: ParsedDocument,
    selected: Sequence[PageScore],
    *,
    max_chars: int,
    max_pages: int,
) -> list[PageChunk]:
    """Group selected pages into bounded chunks, most relevant chunk first.

    Pages are grouped in document order so neighbouring pages (a table and its continuation)
    stay together, then chunks are ordered by their best page score, ties toward earlier pages.
    A single page larger than ``max_chars`` forms its own chunk; the prompt builder then splits
    it by tokens.
    """
    if max_chars < 1 or max_pages < 1:
        raise ValueError("max_chars and max_pages must be positive")
    budget = max(1, max_chars - _HEADER_RESERVE_CHARS)
    scores = {item.page_num: item.score for item in selected}
    groups: list[list[int]] = []
    used = 0
    for page_num in sorted(scores):
        size = estimate_page_chars(parsed_doc, page_num)
        if groups and len(groups[-1]) < max_pages and used + size <= budget:
            groups[-1].append(page_num)
            used += size
        else:
            groups.append([page_num])
            used = size
    ordered = sorted(groups, key=lambda g: (-max(scores[p] for p in g), g[0]))
    return [
        PageChunk(index=i, page_nums=tuple(g), score=max(scores[p] for p in g))
        for i, g in enumerate(ordered, start=1)
    ]


def _rejection_rank(rejected: RejectedField, chunk_index: int) -> tuple[int, int, int]:
    if rejected.proposed_value is not None:
        tier = 0
    elif rejected.reason_code == ReasonCode.LLM_REFUSED:
        tier = 1
    elif rejected.reason_detail.startswith("Missing required field "):
        tier = 3
    else:
        tier = 2
    return (tier, chunk_index, reason_priority(rejected.reason_code))


def _verified_rank(field: VerifiedField, chunk_index: int) -> tuple[int, int, tuple[str, ...]]:
    return (chunk_index, field.page_num, tuple(field.token_ids))


def _decimal_of(value: object) -> Decimal | None:
    text = str(value).strip().replace(",", "").replace("$", "").replace("\u00a0", "")
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _verified_value_key(field: VerifiedField) -> tuple[str, object]:
    normalized = field.value_normalized
    if isinstance(normalized, NormalizedNumeric):
        return ("n", normalized.amount_minor_units)
    return ("s", " ".join(str(normalized).casefold().split()))


def _same_value(proposed: object, field: VerifiedField) -> bool:
    """Whether a rejected proposal states the same value a verified field carries."""
    left = _decimal_of(proposed)
    right = _decimal_of(field.value_raw)
    if left is not None and right is not None:
        return left in {right, right * field.scale_factor}
    return " ".join(str(proposed).casefold().split()) == " ".join(
        field.value_raw.casefold().split()
    )


def _conflict(path: str, detail: str, winner: VerifiedField) -> RejectedField:
    return RejectedField(
        field_path=path,
        proposed_value=winner.value_raw,
        proposed_citation=TokenCitation(
            page_num=winner.page_num,
            token_ids=list(winner.token_ids),
            source_quote=winner.source_quote,
        ),
        reason_code=ReasonCode.SCHEMA_INVALID,
        reason_detail=detail,
    )


def merge_chunk_results(
    results: Sequence[ChunkResult],
) -> tuple[list[VerifiedField], list[RejectedField]]:
    """Merge per-chunk candidates into one value per field, independent of input order.

    A field whose verified candidates all agree takes the one from the earliest (most
    relevant) chunk, ties broken by page number then token ids; the winner keeps its own
    scale factor and currency. A field is routed to review with a conflict reason instead
    when verified candidates disagree, or when a chunk ranked as early or earlier proposed a
    different value that was rejected. A field with no verified candidate keeps its most
    informative rejection: one that proposed a value, then a refusal, then other failures,
    then a plain missing-field marker; ties go to the earliest chunk. Output is sorted by
    field path.
    """
    verified_by_path: dict[str, list[tuple[tuple[int, int, tuple[str, ...]], VerifiedField]]] = {}
    rejected_by_path: dict[str, tuple[tuple[int, int, int], RejectedField]] = {}
    proposals: dict[str, list[tuple[int, RejectedField]]] = {}
    for result in results:
        for verified in result.verified:
            rank = _verified_rank(verified, result.chunk_index)
            verified_by_path.setdefault(verified.field_path, []).append((rank, verified))
        for rejected in result.rejected:
            rank_r = _rejection_rank(rejected, result.chunk_index)
            current_r = rejected_by_path.get(rejected.field_path)
            if current_r is None or rank_r < current_r[0]:
                rejected_by_path[rejected.field_path] = (rank_r, rejected)
            if (
                rejected.proposed_value is not None
                and rejected.reason_code != ReasonCode.LLM_REFUSED
            ):
                proposals.setdefault(rejected.field_path, []).append((result.chunk_index, rejected))
    verified_fields: list[VerifiedField] = []
    conflicts: list[RejectedField] = []
    for path in sorted(verified_by_path):
        ranked = sorted(verified_by_path[path], key=lambda item: item[0])
        (winner_rank, winner) = ranked[0]
        other = next(
            (v for _r, v in ranked[1:] if _verified_value_key(v) != _verified_value_key(winner)),
            None,
        )
        if other is not None:
            conflicts.append(
                _conflict(
                    path,
                    f"Conflicting verified values across chunks: {winner.value_raw!r} "
                    f"(page {winner.page_num}) vs {other.value_raw!r} (page {other.page_num})",
                    winner,
                )
            )
            continue
        earlier = next(
            (
                r
                for chunk_index, r in proposals.get(path, [])
                if chunk_index <= winner_rank[0] and not _same_value(r.proposed_value, winner)
            ),
            None,
        )
        if earlier is not None:
            conflicts.append(
                _conflict(
                    path,
                    f"Conflicting values across chunks: verified {winner.value_raw!r} "
                    f"(page {winner.page_num}) but an earlier chunk proposed "
                    f"{earlier.proposed_value!r} ({earlier.reason_code.value})",
                    winner,
                )
            )
            continue
        verified_fields.append(winner)
    rejected_fields = [
        rejected_by_path[path][1]
        for path in sorted(rejected_by_path)
        if path not in verified_by_path
    ]
    rejected_fields.extend(conflicts)
    rejected_fields.sort(key=lambda r: r.field_path)
    return verified_fields, rejected_fields
