"""Cheap, LLM-free page relevance scoring used to decide which pages to send to a model."""

import re
from dataclasses import dataclass

from core_verify import ParsedDocument, ParsedPage
from core_verify.scale_text import find_scale_mentions
from extract.doc_types.base import DocTypeSpec, FieldSpec

_NUMERIC_TOKEN_RE = re.compile(r"^[(\[]?[$€£]?-?\d[\d,]*(?:\.\d+)?[)\]]?%?$")
_STATEMENT_TITLE_RE = re.compile(
    r"\bconsolidated\s+(?:statements?\s+of\s+(?:operations|income|comprehensive\s+(?:income|loss)"
    r"|earnings|cash\s+flows?|financial\s+(?:position|condition))"
    r"|balance\s+sheets?)"
)
_CONTINUED_RE = re.compile(r"\bcontinued\b")
_WORD_RE = re.compile(r"[a-z][a-z0-9]{2,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "are",
        "any",
        "its",
        "per",
        "primary",
        "reported",
        "present",
        "preserving",
        "normalized",
        "exact",
        "total",
        "amount",
        "period",
        "digit",
        "legal",
        "name",
    }
)

_FIELD_PHRASE_WEIGHT = 3.0
_DOC_PHRASE_WEIGHT = 5.0
_DERIVED_WORD_WEIGHT = 1.0
_SCALE_WEIGHT = 2.0
_NUMERIC_DENSITY_WEIGHT = 6.0
_NUMERIC_DENSITY_CAP = 0.5
_TABLE_WEIGHT = 1.0
_MAX_TABLES_COUNTED = 3
_MAX_HITS_PER_PHRASE = 3
_FIRST_PAGE_BONUS = 2.0
_LEADING_TOKENS = 50
_TITLE_TOKENS = 40
_TITLE_PREFIX_TOKENS = 12
_STATEMENT_TITLE_WEIGHT = 8.0


@dataclass(frozen=True, slots=True)
class PageScore:
    """Relevance score of one page for a document type."""

    page_num: int
    score: float


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _derived_words(field_spec: FieldSpec) -> frozenset[str]:
    words = set(_WORD_RE.findall(field_spec.field_path.replace("_", " ").casefold()))
    words.update(_WORD_RE.findall(field_spec.description.casefold()))
    return frozenset(words - _STOPWORDS)


def _phrase_hits(text: str, phrase: str) -> int:
    return min(text.count(phrase.casefold()), _MAX_HITS_PER_PHRASE)


def _numeric_density(page: ParsedPage) -> float:
    if not page.tokens:
        return 0.0
    numeric = sum(1 for token in page.tokens if _NUMERIC_TOKEN_RE.match(token.text.strip()))
    return numeric / len(page.tokens)


_REFERENCE_WORDS = frozenset({"see", "refer", "in", "under", "our", "to", "and", "with", "of"})


def _opens_with_statement_title(page: ParsedPage) -> bool:
    """Whether the page opens with a financial statement title rather than citing one."""
    leading = " ".join(token.text for token in page.tokens[:_TITLE_TOKENS]).casefold()
    match = _STATEMENT_TITLE_RE.search(leading)
    if match is None:
        return False
    before = leading[: match.start()].split()
    return len(before) <= _TITLE_PREFIX_TOKENS and not _REFERENCE_WORDS.intersection(before[-3:])


def score_page(page: ParsedPage, spec: DocTypeSpec, fields: tuple[FieldSpec, ...]) -> float:
    """Score how likely a page holds values for ``fields`` of ``spec``; higher is better."""
    text = _normalize(page.text)
    score = 0.0
    for phrase in spec.page_keywords:
        score += _DOC_PHRASE_WEIGHT * _phrase_hits(text, phrase)
    for field_spec in fields:
        for phrase in field_spec.keywords:
            score += _FIELD_PHRASE_WEIGHT * _phrase_hits(text, phrase)
        if not field_spec.keywords:
            for word in sorted(_derived_words(field_spec)):
                score += _DERIVED_WORD_WEIGHT * _phrase_hits(text, word)
    if any(field_spec.supports_scale for field_spec in fields) and find_scale_mentions(text):
        score += _SCALE_WEIGHT
    if _opens_with_statement_title(page):
        score += _STATEMENT_TITLE_WEIGHT
    score += _NUMERIC_DENSITY_WEIGHT * min(_numeric_density(page), _NUMERIC_DENSITY_CAP)
    score += _TABLE_WEIGHT * min(len(page.tables), _MAX_TABLES_COUNTED)
    if page.page_num == 1:
        score += _FIRST_PAGE_BONUS
    return round(score, 4)


def rank_pages(
    parsed_doc: ParsedDocument,
    spec: DocTypeSpec,
    fields: tuple[FieldSpec, ...] | None = None,
) -> list[PageScore]:
    """Return every page scored, best first; ties break toward the lower page number."""
    scored = [
        PageScore(page.page_num, score_page(page, spec, fields or spec.fields))
        for page in parsed_doc.pages
    ]
    scored.sort(key=lambda item: (-item.score, item.page_num))
    return scored


def select_pages(
    parsed_doc: ParsedDocument,
    spec: DocTypeSpec,
    *,
    max_pages: int,
    fields: tuple[FieldSpec, ...] | None = None,
) -> list[PageScore]:
    """Pick up to ``max_pages`` relevant pages, best first, without calling an LLM.

    Pages that open with "continued" pull in the page before them, because the table
    heading and its scale declaration usually live there. Documents with no more than
    ``max_pages`` pages keep every page. When nothing scores above zero the leading pages
    are used so a model still sees the document start.
    """
    if max_pages < 1:
        raise ValueError("max_pages must be at least 1")
    ranked = rank_pages(parsed_doc, spec, fields)
    if len(ranked) <= max_pages:
        return ranked
    chosen = [item for item in ranked if item.score > 0][:max_pages]
    if not chosen:
        chosen = sorted(ranked, key=lambda item: item.page_num)[:max_pages]
    by_num = {page.page_num: page for page in parsed_doc.pages}
    scores = {item.page_num: item for item in ranked}
    selected: dict[int, PageScore] = {item.page_num: item for item in chosen}
    for item in chosen:
        previous = item.page_num - 1
        leading = " ".join(token.text for token in by_num[item.page_num].tokens[:_LEADING_TOKENS])
        if previous >= 1 and previous not in selected and _CONTINUED_RE.search(leading.casefold()):
            if len(selected) >= max_pages:
                weakest = min(selected.values(), key=lambda s: (s.score, -s.page_num))
                if weakest.score >= scores[previous].score or weakest.page_num == item.page_num:
                    continue
                del selected[weakest.page_num]
            selected[previous] = scores[previous]
    return sorted(selected.values(), key=lambda item: (-item.score, item.page_num))
