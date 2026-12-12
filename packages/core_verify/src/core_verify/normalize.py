"""Pure number, date, and currency-text parsing shared by verification and reconciliation."""

import math
import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation

_SYMBOL_CURRENCY_MAP: dict[str, frozenset[str]] = {
    "€": frozenset({"EUR"}),
    "£": frozenset({"GBP"}),
    "¥": frozenset({"JPY", "CNY"}),
    "₹": frozenset({"INR"}),
    "$": frozenset({"USD", "CAD", "AUD", "NZD", "SGD", "HKD", "MXN"}),
}

_CURRENCY_SYMBOL_CLASS = "".join(re.escape(sym) for sym in _SYMBOL_CURRENCY_MAP)

_CURRENCY_SYMBOLS_PATTERN = rf"[{_CURRENCY_SYMBOL_CLASS}]"

_ISO_CURRENCY_CODES = frozenset(
    {
        "USD",
        "EUR",
        "GBP",
        "JPY",
        "CAD",
        "AUD",
        "CHF",
        "INR",
        "CNY",
        "NZD",
        "SGD",
        "HKD",
        "MXN",
        "SEK",
        "NOK",
        "DKK",
        "PLN",
        "ZAR",
        "BRL",
        "KRW",
        "TWD",
        "THB",
        "MYR",
        "IDR",
        "PHP",
        "CZK",
        "HUF",
        "ILS",
        "AED",
        "SAR",
        "QAR",
        "KWD",
        "BHD",
        "OMR",
        "CLP",
        "COP",
        "PEN",
        "ARS",
        "UYU",
        "RON",
        "BGN",
        "ISK",
        "TRY",
        "RUB",
        "UAH",
        "EGP",
        "NGN",
        "KES",
    }
)

_CONTEXT_ONLY_ISO_CODES = frozenset({"ALL", "TRY", "TOP", "BAM", "CUP", "NAD", "ERN", "MDL", "SOS"})

_STANDALONE_ISO_CODES = _ISO_CURRENCY_CODES - _CONTEXT_ONLY_ISO_CODES

_STANDALONE_CODES_PATTERN = "|".join(sorted(_STANDALONE_ISO_CODES))

_CONTEXT_CODES_PATTERN = "|".join(sorted(_CONTEXT_ONLY_ISO_CODES))

_CURRENCY_CODE_GROUP = rf"(?:(?i:{_STANDALONE_CODES_PATTERN})|{_CONTEXT_CODES_PATTERN})"

_CURRENCY_PAREN_PREFIX_RE = re.compile(rf"^{_CURRENCY_SYMBOLS_PATTERN}\s*\(.*\)$")

_CURRENCY_PREFIX_RE = re.compile(
    rf"^(?:{_CURRENCY_CODE_GROUP}(?=\s|[0-9+\-(.])|{_CURRENCY_SYMBOLS_PATTERN})"
)

_CURRENCY_SUFFIX_RE = re.compile(
    rf"(?:(?:(?<=\s)|(?<=[0-9.)])){_CURRENCY_CODE_GROUP}|{_CURRENCY_SYMBOLS_PATTERN})$"
)

_GLUED_PREFIX_RE = re.compile(rf"(?:^|[\s(+\-])({_CURRENCY_CODE_GROUP})(?=[0-9+\-(.])")

_GLUED_SUFFIX_RE = re.compile(rf"(?<=[0-9.)])({_CURRENCY_CODE_GROUP})(?=$|[\s),.])")

_SPACED_NUMERIC_PREFIX_RE = re.compile(
    rf"(?:^|[\s(+\-])({_CURRENCY_CODE_GROUP})\s+(?=[+\-(]?\d|\.\d)"
)

_UPPER_ISO_TOKEN_RE = re.compile(r"\b([A-Z]{3})\b")

_MONTH_NAMES: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_MDY_LOCALES = frozenset({"en_us", "mdy", "us"})

_DMY_LOCALES = frozenset(
    {"en_gb", "en_au", "en_nz", "en_ie", "eu", "uk", "dmy", "fr", "fr_fr", "fr_be", "fr_ch"}
)

_EU_LANG_CODES = ("de", "es", "it", "nl", "pt", "fr")

_EU_NUMBER_PREFIXES = tuple(f"{code}_" for code in _EU_LANG_CODES)

_EU_DATE_PREFIXES = ("de_", "es_", "it_", "nl_", "pt_")


def normalize_display_text(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", text)
    return " ".join(nfkc.split())


def normalize_locale(locale_hint: str | None) -> str | None:
    if not locale_hint:
        return None
    norm = locale_hint.strip().lower().replace("-", "_")
    return norm or None


def is_eu_number_locale(locale_hint: str | None) -> bool:
    norm = normalize_locale(locale_hint)
    if norm is None:
        return False
    return norm == "eu" or norm in _EU_LANG_CODES or norm.startswith(_EU_NUMBER_PREFIXES)


def locale_date_order(locale_hint: str | None) -> str | None:
    norm = normalize_locale(locale_hint)
    if norm is None:
        return None
    if norm in _MDY_LOCALES:
        return "MDY"
    if norm in _DMY_LOCALES or norm in _EU_LANG_CODES or norm.startswith(_EU_DATE_PREFIXES):
        return "DMY"
    return None


def _strip_leading_sign(s: str, is_negative: bool, sign_seen: bool) -> tuple[str, bool, bool, bool]:
    if s.startswith("-"):
        if sign_seen or is_negative:
            return s, is_negative, sign_seen, False
        return s[1:].strip(), True, True, True
    if s.startswith("+"):
        if sign_seen or is_negative:
            return s, is_negative, sign_seen, False
        return s[1:].strip(), is_negative, True, True
    return s, is_negative, sign_seen, True


def parse_decimal_value(
    raw: str | float | int | Decimal,
    locale_hint: str | None = None,
) -> Decimal | None:
    """Parse a number written in US or European style into a Decimal, or None if it is not one."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, Decimal):
        return raw if raw.is_finite() else None
    if isinstance(raw, int):
        return Decimal(raw)
    if isinstance(raw, float):
        if not math.isfinite(raw):
            return None
        return Decimal(str(raw))

    s = unicodedata.normalize("NFKC", raw).strip()
    if not s:
        return None
    s = s.replace("\u2212", "-")

    is_negative = False
    sign_seen = False

    if s.startswith("(") and s.endswith(")"):
        is_negative = True
        sign_seen = True
        s = s[1:-1].strip()
    elif _CURRENCY_PAREN_PREFIX_RE.match(s):
        is_negative = True
        sign_seen = True
        s = s[0] + s[1:].strip()[1:-1].strip()

    s, is_negative, sign_seen, ok = _strip_leading_sign(s, is_negative, sign_seen)
    if not ok:
        return None

    s = _CURRENCY_PREFIX_RE.sub("", s).strip()
    s = _CURRENCY_SUFFIX_RE.sub("", s).strip()

    if s.startswith("(") and s.endswith(")"):
        if sign_seen or is_negative:
            return None
        is_negative = True
        sign_seen = True
        s = s[1:-1].strip()
        s = _CURRENCY_PREFIX_RE.sub("", s).strip()
        s = _CURRENCY_SUFFIX_RE.sub("", s).strip()

    s, is_negative, sign_seen, ok = _strip_leading_sign(s, is_negative, sign_seen)
    if not ok:
        return None

    s = s.replace(" ", "")
    if is_eu_number_locale(locale_hint):
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})*,\d+", s) or re.fullmatch(r"\d+,\d+", s):
            s = s.replace(".", "").replace(",", ".")
        elif re.fullmatch(r"[1-9]\d{0,2}(?:\.\d{3})+", s):
            s = s.replace(".", "")

    if "," in s:
        if not re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
            return None
        s = s.replace(",", "")

    if not re.fullmatch(r"(?:\d+(?:\.\d+)?|\.\d+)", s):
        return None

    try:
        dec = Decimal(s)
    except InvalidOperation:
        return None
    if not dec.is_finite():
        return None
    return -dec if is_negative else dec


def safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_date_with_ambiguity(
    raw: str,
    locale_hint: str | None,
) -> tuple[date | None, bool]:
    """Parse a date, returning it and whether day and month could be read either way."""
    s = normalize_display_text(raw).strip().rstrip(",;.")
    if not s:
        return None, False

    iso_match = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", s)
    if iso_match:
        y, m, d = int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3))
        return safe_date(y, m, d), False

    dmy_name = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?[\s\-./]+([A-Za-z]+)[\s,\-./]+(\d{4})", s)
    if dmy_name:
        day = int(dmy_name.group(1))
        month = _MONTH_NAMES.get(dmy_name.group(2).lower())
        year = int(dmy_name.group(3))
        if month is not None:
            return safe_date(year, month, day), False

    mdy_name = re.fullmatch(r"([A-Za-z]+)[.\s\-/]+(\d{1,2})(?:st|nd|rd|th)?[\s,.\-/]+(\d{4})", s)
    if mdy_name:
        month = _MONTH_NAMES.get(mdy_name.group(1).lower())
        day = int(mdy_name.group(2))
        year = int(mdy_name.group(3))
        if month is not None:
            return safe_date(year, month, day), False

    ymd_name = re.fullmatch(r"(\d{4})[\s\-./]+([A-Za-z]+)[\s\-./]+(\d{1,2})", s)
    if ymd_name:
        year = int(ymd_name.group(1))
        month = _MONTH_NAMES.get(ymd_name.group(2).lower())
        day = int(ymd_name.group(3))
        if month is not None:
            return safe_date(year, month, day), False

    num_match = re.fullmatch(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})", s)
    if num_match:
        a = int(num_match.group(1))
        b = int(num_match.group(2))
        y = int(num_match.group(3))

        if 1 <= a <= 12 and 1 <= b <= 12:
            if a == b:
                return safe_date(y, a, b), False
            order = locale_date_order(locale_hint)
            if order == "MDY":
                return safe_date(y, a, b), False
            if order == "DMY":
                return safe_date(y, b, a), False
            return None, True

        if a > 12 and 1 <= b <= 12:
            return safe_date(y, b, a), False
        if b > 12 and 1 <= a <= 12:
            return safe_date(y, a, b), False

    return None, False


def to_minor_units(value: Decimal, *, minor_digits: int = 2, exact: bool = False) -> int | None:
    """Convert a decimal amount to integer minor units.

    Rounds half-even by default; with ``exact`` returns None when the amount has more
    fractional digits than ``minor_digits`` allow.
    """
    scaled = value * (Decimal(10) ** minor_digits)
    if exact and scaled % 1 != 0:
        return None
    return int(scaled.to_integral_value())
