"""Currency guard: a cited amount must be in the currency its table or sentence is in.

A candidate states the currency it was read in ("USD"). Next to the table (its caption, scale
note and cells) or in the sentence of a figure quoted from text, symbols, ISO codes and
currency names say what the amounts are. A candidate whose currency is not among them is read
in the wrong unit, whatever its digits say. When nothing names a currency, or only the plain
dollar sign appears, the candidate stands.
"""

import re
from collections.abc import Collection

from core_verify.labels import caption_of
from core_verify.models import (
    FieldCandidate,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    RejectedField,
)
from core_verify.periods import locate_cell
from core_verify.prose import has_digit, is_prose_citation, sentence_of, token_indexes
from core_verify.table_headers import is_header_row

_SYMBOLS = {
    "€": {"EUR"},
    "£": {"GBP"},
    "¥": {"JPY", "CNY"},
    "₹": {"INR"},
    "₩": {"KRW"},
    "₽": {"RUB"},
    "₪": {"ILS"},
    "us$": {"USD"},
    "c$": {"CAD"},
    "a$": {"AUD"},
    "hk$": {"HKD"},
}
_NAMES = (
    (r"\beuros?\b", {"EUR"}),
    (r"\bpounds? sterling\b|\bsterling\b|\bbritish pounds?\b", {"GBP"}),
    (r"\bjapanese yen\b|\byen\b", {"JPY"}),
    (r"\byuan\b|\brenminbi\b|\brmb\b", {"CNY"}),
    (r"\bswiss francs?\b", {"CHF"}),
    (r"\bcanadian dollars?\b", {"CAD"}),
    (r"\baustralian dollars?\b", {"AUD"}),
    (r"\bhong kong dollars?\b", {"HKD"}),
    (r"\b(?:u\.?s\.?|united states) dollars?\b", {"USD"}),
    (r"\bindian rupees?\b|\brupees?\b", {"INR"}),
    (r"\bbrazilian reais\b|\breais\b", {"BRL"}),
    (r"\bmexican pesos?\b", {"MXN"}),
    # Words that name a family of currencies: they rule out the dollar without saying which.
    (r"\bpesos?\b", {"MXN", "ARS", "COP", "CLP", "PHP", "UYU", "DOP", "CUP"}),
    (r"\bbrazilian reals?\b", {"BRL"}),
    (r"\b(?:korean|south korean|north korean) won\b|\bin (?:\w+ of )?won\b", {"KRW", "KPW"}),
    (r"\blir[ae]\b|\bliras\b", {"TRY", "LBP", "EGP", "SYP"}),
    (r"\b(?:south african )?rand\b(?=\s*[)\]]|\s*$)|\bsouth african rand\b", {"ZAR"}),
    (r"\br(?:ou|u)bles?\b", {"RUB", "BYN"}),
    (r"\bzlot(?:y|ys|ych)\b", {"PLN"}),
    (r"\bkron(?:a|or|e|er)\b", {"SEK", "NOK", "DKK", "ISK", "CZK"}),
    (r"\bfrancs?\b", {"CHF", "XAF", "XOF", "XPF", "BIF", "CDF", "DJF", "GNF", "KMF", "RWF"}),
    (r"\bdirhams?\b", {"AED", "MAD"}),
    (r"\briyals?\b|\brials?\b", {"SAR", "QAR", "OMR", "YER", "IRR"}),
    (r"\bbaht\b", {"THB"}),
    (r"\bringgit\b", {"MYR"}),
    (r"\bdong\b", {"VND"}),
    (r"\bshekels?\b|\bsheqalim\b", {"ILS"}),
    (r"\bnaira\b", {"NGN"}),
)
# Codes that are also common tickers, acronyms or words (NIO, SAR, COP, PHP, SCR, SDG ...) are
# left out: reading them as money would reject figures of companies that merely mention them.
_ISO = frozenset(
    [
        "AED",
        "AFN",
        "AOA",
        "AUD",
        "AWG",
        "AZN",
        "BBD",
        "BDT",
        "BGN",
        "BHD",
        "BIF",
        "BMD",
        "BND",
        "BRL",
        "BSD",
        "BWP",
        "BYN",
        "BZD",
        "CAD",
        "CHF",
        "CLP",
        "CNY",
        "CZK",
        "DJF",
        "DKK",
        "DZD",
        "EGP",
        "ERN",
        "EUR",
        "FJD",
        "GBP",
        "GHS",
        "GIP",
        "GMD",
        "GNF",
        "GTQ",
        "GYD",
        "HKD",
        "HNL",
        "HRK",
        "HUF",
        "IDR",
        "ILS",
        "INR",
        "IQD",
        "IRR",
        "ISK",
        "JMD",
        "JOD",
        "JPY",
        "KES",
        "KGS",
        "KHR",
        "KMF",
        "KRW",
        "KWD",
        "KYD",
        "KZT",
        "LAK",
        "LBP",
        "LKR",
        "LRD",
        "LSL",
        "LYD",
        "MDL",
        "MGA",
        "MKD",
        "MMK",
        "MVR",
        "MWK",
        "MXN",
        "MYR",
        "MZN",
        "NGN",
        "NOK",
        "NZD",
        "OMR",
        "PAB",
        "PGK",
        "PKR",
        "PYG",
        "QAR",
        "RUB",
        "RWF",
        "SBD",
        "SEK",
        "SGD",
        "SLL",
        "SZL",
        "THB",
        "TJS",
        "TMT",
        "TND",
        "TWD",
        "TZS",
        "UAH",
        "UGX",
        "USD",
        "UYU",
        "UZS",
        "VES",
        "VND",
        "VUV",
        "WST",
        "XAF",
        "XCD",
        "XOF",
        "XPF",
        "YER",
        "ZAR",
        "ZMW",
        "RMB",
    ]
)
# The rest of ISO 4217, but for the codes that are also plain words or well-known tickers (ALL,
# AMD, TOP, TRY, PEN, CUP, SOS, MOP, BOB). These read as money only where the words around them
# say so ("Amounts in PLN millions", "(SAR)"): elsewhere they are tickers, names or acronyms.
_ISO_CONTEXT = frozenset(
    [
        "ANG", "ARS", "BAM", "BTN", "CDF", "COP", "CRC", "CVE", "DOP", "ETB", "FKP", "GEL",
        "HTG", "KPW", "MAD", "MNT", "MRU", "MUR", "NAD", "NIO", "NPR", "PHP", "PLN", "RON",
        "RSD", "SAR", "SCR", "SDG", "SHP", "SLE", "SRD", "SSP", "STN", "SVC", "SYP", "TTD",
        "ZWL",
    ]
)  # fmt: skip
_ISO_RE = re.compile(r"(?<![A-Za-z])[A-Z]{3}(?![A-Za-z])")
_CODE = r"(?<![A-Za-z])([A-Z]{3})(?![A-Za-z])"
# A code that is also a plain word or a ticker names a currency only beside a money or unit word:
# after "amounts", "denominated", "presented in" and the like, after "in" when the code ends the
# phrase or is followed by a unit ("in PLN millions"), or before a unit ("PLN millions"). A bare
# "(NIO)" after a name, or "in PHP software", is not money.
_UNIT = r"(?i:millions?|thousands?|billions?|000s?|bn|m)\b"
_CONTEXT_BEFORE_RE = re.compile(
    r"\b(?i:amounts?|denominated|(?:presented|stated|expressed|reported|denominated)\s+in)\s+"
    + _CODE
)
_CONTEXT_IN_RE = re.compile(r"\b(?i:in)\s+" + _CODE + r"(?=\s*(?:$|[.,;:)\]]|" + _UNIT + "))")
_CONTEXT_AFTER_RE = re.compile(_CODE + r"\s*(?:(?i:in)\s+" + _UNIT + "|" + _UNIT + ")")
_ISO_BEFORE_NUMBER_RE = re.compile(r"(?<![A-Za-z])([A-Z]{3})\s?[$€£¥]?\s?\(?\d")
_ISO_AFTER_NUMBER_RE = re.compile(
    r"\d\)?\s?(?:[mbk]n?|million|billion|thousand)?\s?([A-Z]{3})(?![A-Za-z])"
)
_WINDOW_TOKENS = 30


def currencies_named(text: str, *, names: bool = True, iso: str = "any") -> set[str]:
    """ISO codes of the currencies that ``text`` names by symbol, code and, if asked, name.

    ``iso`` says where an upper-case ISO code counts: "any" (a caption, header or scale note:
    every code that is not a common acronym, and the others where the words around them name
    money, as in "Amounts in PLN millions"), "adjacent" (only right before or after a number),
    "label" (a row label: only in brackets or before a unit) or "none".
    """
    found: set[str] = set()
    lowered = text.casefold()
    for symbol, codes in _SYMBOLS.items():
        if symbol in lowered:
            found |= codes
    for pattern, codes in _NAMES if names else ():
        if re.search(pattern, lowered):
            found |= codes
    plain: list[str] = []
    named: list[str] = []
    if iso == "any":
        plain = [c for c in _ISO_RE.findall(text) if c in _ISO]
        named = _in_context(text, _CONTEXT_BEFORE_RE, _CONTEXT_IN_RE, _CONTEXT_AFTER_RE)
    elif iso == "label":
        plain = _LABEL_BEFORE_RE.findall(text)
        named = _in_context(text, _CONTEXT_BEFORE_RE, _CONTEXT_AFTER_RE)
    elif iso == "adjacent":
        plain = [
            *_ISO_BEFORE_NUMBER_RE.findall(text),
            *_ISO_AFTER_NUMBER_RE.findall(text),
        ]
    for code in plain:
        if code in _ISO:
            found.add("CNY" if code == "RMB" else code)
    for code in named:
        if code in _ISO or code in _ISO_CONTEXT:
            found.add("CNY" if code == "RMB" else code)
    return found


_LABEL_BEFORE_RE = re.compile(r"[(\[]\s*" + _CODE)


def _in_context(text: str, *patterns: re.Pattern[str]) -> list[str]:
    return [code for pattern in patterns for code in pattern.findall(text)]


_MARK_RE = re.compile(
    r"^\s*(?:\(\s*\w{1,2}\s*\)|\[\s*\w{1,2}\s*\]|[*\u2020\u2021]+|notes?\b)", re.I
)
_BRACKETED_RE = re.compile(r"[(\[]([^)\]]*)[)\]]")
_MIN_NOTE_WORDS = 4


_MONEY_WORD_RE = re.compile(r"\b(?:revenues?|sales|income|cash|amounts?|total)\b", re.IGNORECASE)
_SOLE_CODE_BRACKET_RE = re.compile(r"(?P<before>[^()\[\]]*?)[(\[]\s*(?P<code>[A-Z]{3})\s*[)\]]")
_ENTITY_SUFFIXES = frozenset(
    ["inc", "corp", "ltd", "co", "plc", "llc", "holdings", "group", "limited", "corporation"]
)


def _sole_code_beside_money_word(label: str) -> set[str]:
    """A lone bracketed code on a label that names money ("Other revenue (PLN)") is a currency,
    unless it follows an entity name ("Nio Inc. (NIO)"), where it is a ticker."""
    if not _MONEY_WORD_RE.search(label):
        return set()
    found: set[str] = set()
    for match in _SOLE_CODE_BRACKET_RE.finditer(label):
        code = match.group("code")
        if code not in _ISO_CONTEXT:
            continue
        words = match.group("before").split()
        last = words[-1].strip(".,") if words else ""
        if last.casefold() in _ENTITY_SUFFIXES:
            continue
        if last[:1].isupper() and not _MONEY_WORD_RE.fullmatch(last) and len(words) > 1:
            continue
        found.add(code)
    return found


def _label_cell_currencies(label: str) -> set[str]:
    """Currencies a row label names in brackets or before a unit: "Revenue (EUR)"."""
    found = currencies_named(label, names=False, iso="label")
    found |= _sole_code_beside_money_word(label)
    for inner in _BRACKETED_RE.findall(label):
        found |= currencies_named(inner, names=True, iso="none")
    return found


def _is_note_row(row: list[str]) -> bool:
    """A row that is a sentence, not a line of figures: a footnote under a table."""
    if not row or not row[0].strip() or any(has_digit(cell) for cell in row[1:]):
        return False
    first = row[0]
    return bool(_MARK_RE.match(first)) or len(first.split()) >= _MIN_NOTE_WORDS


def _note_and_label_currencies(table: list[list[str]], header_rows: int) -> set[str]:
    """Currencies named in the label column of a table and in its footnote rows."""
    found: set[str] = set()
    for row in table[header_rows:]:
        if not row or not row[0].strip():
            continue
        if _is_note_row(row):
            found |= currencies_named(" ".join(c for c in row if c.strip()))
        else:
            found |= _label_cell_currencies(row[0])
    return found


def _named_around(page: ParsedPage, cited: list[int]) -> set[str]:
    """The currencies named around a cited figure: by symbol or code in the cells of its table,
    by name too in its caption and scale note or in its sentence."""
    layouts = page.table_layouts
    located = locate_cell(page, cited) if layouts is not None else None
    if located is not None and layouts is not None:
        t, _row, _cell = located
        table = page.tables[t]
        table_text = " ".join(" ".join(row) for row in table)
        header_rows = 0
        while header_rows < len(table) and is_header_row(table[header_rows]):
            header_rows += 1
        header_text = " ".join(" ".join(row) for row in table[:header_rows])
        body_text = " ".join(" ".join(row[1:]) for row in table[header_rows:])
        layout = layouts[t]
        start = max(0, layout.start - _WINDOW_TOKENS)
        near = " ".join(tok.text for tok in page.tokens[start : layout.start])
        return (
            currencies_named(f"{caption_of(page, layout)} {near}")
            | currencies_named(table_text, names=False, iso="none")
            | currencies_named(header_text, names=False)
            | currencies_named(body_text, names=False, iso="adjacent")
            | _note_and_label_currencies(table, header_rows)
        )
    if layouts is None or is_prose_citation(page, cited):
        numeric = [i for i in cited if has_digit(page.tokens[i].text)]
        if not numeric:
            return set()
        return currencies_named(sentence_of(page, numeric[0]), iso="adjacent")
    return set()


_SYMBOL_CODES = {
    "US$": "USD",
    "USD$": "USD",
    "$USD": "USD",
    "$US": "USD",
    "USDOLLAR": "USD",
    "USDOLLARS": "USD",
    "UNITEDSTATESDOLLAR": "USD",
    "UNITEDSTATESDOLLARS": "USD",
    "€": "EUR",
    "EUR€": "EUR",
    "€EUR": "EUR",
    "EURO": "EUR",
    "EUROS": "EUR",
    "£": "GBP",
    "GBP£": "GBP",
    "£GBP": "GBP",
    "₹": "INR",
    "₩": "KRW",
    "₽": "RUB",
    "₪": "ILS",
    "JP¥": "JPY",
    "CN¥": "CNY",
    "C$": "CAD",
    "CA$": "CAD",
    "CAD$": "CAD",
    "A$": "AUD",
    "AU$": "AUD",
    "AUD$": "AUD",
    "HK$": "HKD",
    "NZ$": "NZD",
    "S$": "SGD",
}


def _is_iso_shaped(text: str) -> bool:
    return len(text) == 3 and text.isascii() and text.isalpha()


def normalize_currency_symbols(
    parsed_doc: ParsedDocument, candidates: list[FieldCandidate]
) -> list[FieldCandidate]:
    """Replace a currency written as a symbol ("US$", "EUR") by its ISO 4217 code.

    The map is fixed. The plain dollar sign names no single currency: it becomes USD only
    when the document itself names US dollars (code, "US$" or "U.S. dollars") and nothing
    around the cited figure names another currency. A symbol that stays ambiguous (the yen
    sign, a bare dollar sign without that evidence) is left as written and then fails schema
    validation. Codes that are already three letters are never touched.
    """
    pages = {page.page_num: page for page in parsed_doc.pages}
    doc_names_usd: bool | None = None
    out: list[FieldCandidate] = []
    for candidate in candidates:
        raw = candidate.currency
        if raw is None or _is_iso_shaped(raw.strip()):
            out.append(candidate)
            continue
        key = re.sub(r"[\s.]", "", raw).upper()
        code = _SYMBOL_CODES.get(key)
        if key == "$" and candidate.citation is not None:
            page = pages.get(candidate.citation.page_num)
            cited = token_indexes(page, candidate.citation.token_ids) if page else []
            if page is not None and cited:
                if doc_names_usd is None:
                    doc_names_usd = "USD" in currencies_named(
                        " ".join(p.text for p in parsed_doc.pages)
                    )
                if doc_names_usd and _named_around(page, cited) <= {"USD"}:
                    code = "USD"
        if code is not None:
            candidate = candidate.model_copy(update={"currency": code})
        out.append(candidate)
    return out


def apply_currency_guard(
    parsed_doc: ParsedDocument,
    candidates: list[FieldCandidate],
    field_paths: Collection[str],
) -> tuple[list[FieldCandidate], list[RejectedField]]:
    """Reject candidates whose stated currency is not the one named around their citation."""
    paths = set(field_paths)
    pages = {page.page_num: page for page in parsed_doc.pages}
    safe: list[FieldCandidate] = []
    rejected: list[RejectedField] = []
    for candidate in candidates:
        problem: str | None = None
        page = pages.get(candidate.citation.page_num) if candidate.citation else None
        if (
            candidate.field_path in paths
            and candidate.status == "extracted"
            and candidate.currency
            and candidate.citation is not None
            and page is not None
        ):
            cited = token_indexes(page, candidate.citation.token_ids)
            named = _named_around(page, cited) if cited else set()
            code = candidate.currency.strip().upper()
            if named and code not in named:
                problem = f"the amounts are in {', '.join(sorted(named))}, not {code}"
        if problem is None:
            safe.append(candidate)
        else:
            rejected.append(
                RejectedField(
                    field_path=candidate.field_path,
                    proposed_value=candidate.value,
                    proposed_citation=candidate.citation,
                    reason_code=ReasonCode.VALUE_MISMATCH,
                    reason_detail=f"Currency mismatch: {problem}",
                )
            )
    return safe, rejected
