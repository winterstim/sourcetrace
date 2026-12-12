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
_CURRENCY_NAMES = (
    r"(?:dollars?|euros?|pounds?(?:\s+sterling)?|yen|yuan|renminbi|rmb|francs?|rupees?|pesos?"
    r"|reais|real|rand|won|kron(?:a|or|e|er)|zlotys?|zloty|forints?|rubles?|roubles?|shekels?"
    r"|lira|liras|ringgit|baht|dirhams?|riyals?|dinars?|koruna|korun)"
)
# "Japanese yen", "Hong Kong dollars", "Swiss francs": up to two words before the currency name.
_MONEY = rf"(?:{_COUNTRY}\s+|(?:[a-z.]+\s+){{1,2}}?)?{_CURRENCY_NAMES}"
# A three-letter ISO code is upper case in a declaration ("CHF millions", "in millions of EUR").
_ISO = r"(?-i:[A-Z]{3})"
_CCY_PREFIX = rf"(?:[$£€¥]\s*|(?:us\$|usd)\s+|{_ISO}\s+|(?:{_MONEY})\s+)"
_WORD = r"(?P<w>thousands?|millions?|billions?|trillions?)"
# "tens of thousands", "hundreds of millions": a multiple of the scale word.
_MULTIPLE = r"(?:(?P<m>tens|hundreds)\s+of\s+)?"
_SCALE_WORD = rf"{_MULTIPLE}{_WORD}"

# "in millions", "in $ millions", "in CHF millions", "in thousands of US dollars",
# "in millions of RMB". "in thousands of shares/units" is a count, not a currency scale, so a
# following "of <non-money>" is excluded.
_IN_SCALE_RE = re.compile(
    rf"\bin\s+(?:{_CCY_PREFIX})?{_SCALE_WORD}\b"
    rf"(?!\s+of\s+(?!{_MONEY}\b|{_ISO}\b|(?:{_CURRENCY_NAMES})\b))",
    re.IGNORECASE,
)
# "Millions of U.S. dollars", "(Thousands of dollars)" without a leading "in".
_OF_MONEY_RE = re.compile(rf"\b{_SCALE_WORD}\s+of\s+(?:{_MONEY}\b|{_ISO}\b)", re.IGNORECASE)
# "(millions)", "(thousands)": a bare scale word in brackets is a declaration too.
_BARE_RE = re.compile(rf"\(\s*{_SCALE_WORD}\s*\)", re.IGNORECASE)
# "(000s)", "(in 000s)", "$000s", "'000", "(000's omitted)".
_ZERO_RE = re.compile(
    r"\(\s*(?:in\s+)?000['\u2019]?s\s*\)|['\u2019$]000s?\b|\b000['\u2019]?s\s+omitted",
    re.IGNORECASE,
)
# A scale word, however it is introduced; one that no pattern above classified is unclassified.
_ANY_SCALE_WORD_RE = re.compile(
    r"\b(?:thousands?|millions?|billions?|trillions?)\b|\b000['\u2019]?s\b", re.IGNORECASE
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
SCALE_FACTORS = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "trillion": 1_000_000_000_000,
}
_MULTIPLES = {"tens": 10, "hundreds": 100}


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


def _factor_of(match: re.Match[str]) -> int:
    factor = SCALE_FACTORS[match.group("w").casefold().rstrip("s")]
    multiple = match.group("m")
    return factor * _MULTIPLES[multiple.casefold()] if multiple else factor


def find_scale_mentions(text: str) -> list[ScaleMention]:
    """Return scale declarations in ``text`` ordered by position, overlaps removed."""
    raw: list[tuple[int, int, int]] = []
    for pattern in (_IN_SCALE_RE, _OF_MONEY_RE, _BARE_RE):
        raw.extend((m.start(), m.end(), _factor_of(m)) for m in pattern.finditer(text))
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


def has_unclassified_scale_word(text: str) -> bool:
    """Whether ``text`` names a scale ("thousands", "000s") that no declaration pattern read.

    A scale word that cannot be classified may still change what a number means, so a caller
    that sees one next to a table must not read the table's figures as plain units.
    """
    covered = [(m.start, m.end) for m in find_scale_mentions(text)]
    return any(
        not any(start < word.end() and word.start() < end for start, end in covered)
        for word in _ANY_SCALE_WORD_RE.finditer(text)
    )


def is_scale_note(text: str) -> bool:
    """Whether a short line (header-note sized) contains a scale declaration."""
    return len(text) <= MAX_DECLARATION_CHARS and bool(find_scale_mentions(text))


def explicit_units_declared(text: str) -> bool:
    """Whether ``text`` states amounts are in whole units ("in dollars", "actual")."""
    return bool(_EXPLICIT_UNITS_RE.search(text))
