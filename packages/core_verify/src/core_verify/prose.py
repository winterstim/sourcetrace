"""Text outside tables: the sentence of a cited number and the scale word right after it."""

import re

from core_verify.models import ParsedPage
from core_verify.scale_text import SCALE_FACTORS

_SENTENCE_END_RE = re.compile(r"[.!?]\s+(?=[A-Z])")
_SCALE_WORD_RE = re.compile(r"^(thousand|million|billion)s?[.,;:)]*$", re.IGNORECASE)
_BEFORE_TOKENS = 120
_AFTER_TOKENS = 15


def token_indexes(page: ParsedPage, token_ids: list[str]) -> list[int]:
    """Positions of ``token_ids`` among the tokens of ``page`` (unknown ids are dropped)."""
    positions = {token.token_id: i for i, token in enumerate(page.tokens)}
    return [positions[t] for t in token_ids if t in positions]


def has_digit(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def is_prose_citation(page: ParsedPage, cited: list[int]) -> bool:
    """True when the numbers of the citation lie outside every table of a page with geometry.

    Pages without recorded table geometry (PDF) cannot tell a table row from a sentence, so
    nothing on them is treated as running text here.
    """
    numeric = [i for i in cited if has_digit(page.tokens[i].text)]
    layouts = page.table_layouts
    if not numeric or layouts is None:
        return False
    return not any(layout.start <= i < layout.end for layout in layouts for i in numeric)


def sentence_parts(page: ParsedPage, first: int) -> tuple[str, str]:
    """The sentence around the token at ``first``: the text before it and the text after it."""
    texts = [token.text for token in page.tokens]
    before = " ".join(texts[max(0, first - _BEFORE_TOKENS) : first])
    after = " ".join(texts[first : first + _AFTER_TOKENS])
    ends = list(_SENTENCE_END_RE.finditer(before))
    if ends:
        before = before[ends[-1].end() :]
    end = _SENTENCE_END_RE.search(after)
    if end:
        after = after[: end.start() + 1]
    return before, after


def sentence_of(page: ParsedPage, first: int) -> str:
    """The sentence around the token at ``first``: text before it and after it."""
    before, after = sentence_parts(page, first)
    return f"{before} {after}"


def scale_word_after(page: ParsedPage, index: int) -> tuple[int, int] | None:
    """(token index, factor) of a scale word ("million") right after the token at ``index``."""
    nxt = index + 1
    if nxt >= len(page.tokens):
        return None
    match = _SCALE_WORD_RE.match(page.tokens[nxt].text)
    if match is None:
        return None
    return nxt, SCALE_FACTORS[match.group(1).casefold()]


def prose_scale_problem(
    page: ParsedPage,
    cited: list[int],
    scale_factor: int,
    scale_ids: frozenset[str],
) -> str | None:
    """Why a figure quoted from running text is not read in the right scale, or None.

    Text states its scale in words next to the number ("$94.6 billion"), so the number must be
    followed by such a word, the candidate must carry that word's factor, and the word must be
    among the cited or scale-cited tokens.
    """
    numeric = [i for i in cited if has_digit(page.tokens[i].text)]
    found = scale_word_after(page, max(numeric))
    if found is None:
        return "a figure in running text must be followed by a scale word such as million"
    word_index, factor = found
    if scale_factor != factor:
        return f"the scale word after the figure means {factor}, the candidate uses {scale_factor}"
    word_id = page.tokens[word_index].token_id
    if word_id not in scale_ids and word_id not in {page.tokens[i].token_id for i in cited}:
        return "the scale word after the figure is not cited"
    return None
