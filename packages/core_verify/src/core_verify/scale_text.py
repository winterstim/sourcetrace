"""Shared recognizer for scale declarations ("in millions", "(000's omitted)", ...).

html_split uses it to decide which lines are scale notes worth carrying into a sub-page, and
scale.py uses it to find the declaration tokens a scaled value may cite. Both must agree, so
the pattern lives here once.
"""

import re
from dataclasses import dataclass

# A declaration line longer than this is prose, not a header note.
MAX_DECLARATION_CHARS = 240

_COUNTRY = r"(?:u\.?s\.?|united\s+states|canadian|australian)"
_MONEY = rf"(?:{_COUNTRY}\s+)?(?:dollars?|euros?|pounds?|yen)"
_CCY_PREFIX = r"(?:[$£€]\s*|(?:us\$|usd|eur|gbp)\s+)"
_WORD = r"(?P<w>thousands?|millions?|billions?)"

# "in millions", "in $ millions", "in thousands of US dollars". "in thousands of shares/units"
# is a count, not a currency scale, so a following "of <non-money>" is excluded.
_IN_SCALE_RE = re.compile(
    rf"\bin\s+(?:{_COUNTRY}\s+)?(?:{_CCY_PREFIX})?{_WORD}\b(?!\s+of\s+(?!{_MONEY}\b))",
    re.IGNORECASE,
)
# "Millions of U.S. dollars", "(Thousands of dollars)" without a leading "in".
_OF_MONEY_RE = re.compile(rf"\b{_WORD}\s+of\s+{_MONEY}\b", re.IGNORECASE)
# "(000s)", "(in 000s)", "$000s", "'000", "(000's omitted)".
_ZERO_RE = re.compile(
    r"\(\s*(?:in\s+)?000['\u2019]?s\s*\)|['\u2019$]000s?\b|\b000['\u2019]?s\s+omitted",
    re.IGNORECASE,
)
_EXCEPTION_RE = re.compile(r"\b(?:except|excluding|other\s+than)\b", re.IGNORECASE)
# "(net income in millions and shares in thousands)": the second scale belongs to share rows.
_COUNT_SUBJECT_RE = re.compile(
    r"\b(?:shares?|units?|share\s+data|per[\s-]share(?:\s+data)?)\s*$", re.IGNORECASE
)
_EXPLICIT_UNITS_RE = re.compile(
    rf"\bin\s+(?:whole\s+)?(?:{_COUNTRY}\s+)?(?:dollars?|euros?|pounds?)\b"
    r"|\bactual\s+(?:dollars?|amounts?|euros?|pounds?)\b|\(\s*actual\s*\)|\bwhole\s+dollars?\b",
    re.IGNORECASE,
)
SCALE_FACTORS = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}


@dataclass(frozen=True, slots=True)
class ScaleMention:
    """One scale declaration found in text, as a character span and its factor.

    ``secondary`` marks a declaration that qualifies an exception inside a primary one, such
    as "shares in thousands" in "(in millions, except shares in thousands)", or that names
    counts rather than amounts, as in "(net income in millions and shares in thousands)".
    """

    start: int
    end: int
    factor: int
    secondary: bool


def _factor_of(word: str) -> int:
    return SCALE_FACTORS[word.casefold().rstrip("s")]


def find_scale_mentions(text: str) -> list[ScaleMention]:
    """Return scale declarations in ``text`` ordered by position, overlaps removed."""
    raw: list[tuple[int, int, int]] = []
    for pattern in (_IN_SCALE_RE, _OF_MONEY_RE):
        raw.extend((m.start(), m.end(), _factor_of(m.group("w"))) for m in pattern.finditer(text))
    raw.extend((m.start(), m.end(), 1_000) for m in _ZERO_RE.finditer(text))
    raw.sort()
    mentions: list[ScaleMention] = []
    last_end = -1
    for start, end, factor in raw:
        if start < last_end:
            continue
        before = text[max(0, start - 160) : start]
        cut = before.rfind("(")
        segment = before[cut + 1 :] if cut >= 0 else before
        secondary = bool(
            _EXCEPTION_RE.search(segment)
            or _COUNT_SUBJECT_RE.search(text[max(0, start - 30) : start])
        )
        mentions.append(ScaleMention(start, end, factor, secondary))
        last_end = end
    return mentions


def is_scale_note(text: str) -> bool:
    """Whether a short line (header-note sized) contains a scale declaration."""
    return len(text) <= MAX_DECLARATION_CHARS and bool(find_scale_mentions(text))


def explicit_units_declared(text: str) -> bool:
    """Whether ``text`` states amounts are in whole units ("in dollars", "actual")."""
    return bool(_EXPLICIT_UNITS_RE.search(text))
