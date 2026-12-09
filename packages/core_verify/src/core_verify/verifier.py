import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Literal

from rapidfuzz import fuzz

from core_verify.models import (
    VALID_VALUE_TYPES,
    BBoxNorm,
    FieldCandidate,
    NormalizedNumeric,
    PageToken,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    RejectedField,
    TokenCitation,
    VerificationReport,
    VerifiedField,
)
from core_verify.tokens import DEFAULT_PADDED_BOX_EPS, tokens_in_padded_box, union_bbox

_VALID_STATUSES = frozenset({"extracted", "refused"})
_LOW_OCR_CONFIDENCE = 60.0
_FUZZY_MIN_SCORE = 90.0
_LOW_CONF_QUOTE_FLOOR = 50.0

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

_SCALE_ALPHA_KEYWORDS: dict[int, frozenset[str]] = {
    10: frozenset({"ten", "tens"}),
    100: frozenset({"hundred", "hundreds"}),
    1_000: frozenset({"thousand", "thousands", "k"}),
    1_000_000: frozenset({"million", "millions", "mm", "m"}),
    1_000_000_000: frozenset({"billion", "billions", "bn", "b"}),
}
_THOUSAND_ZERO_HEADER_RE = re.compile(rf"(?:^|[\s(/'{_CURRENCY_SYMBOL_CLASS}])000s?(?:$|[\s)/])")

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


@dataclass(slots=True)
class _ValidatedCandidate:
    norm_currency: str | None
    cand_dec: Decimal | None
    cand_date: date | None
    cand_date_ambig: bool


def _normalize_text(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", text)
    return " ".join(nfkc.split()).casefold()


def _normalize_display_text(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", text)
    return " ".join(nfkc.split())


def _normalize_locale(locale_hint: str | None) -> str | None:
    if not locale_hint:
        return None
    norm = locale_hint.strip().lower().replace("-", "_")
    return norm or None


def _digits_only(text: str) -> list[str]:
    return re.findall(r"\d+", unicodedata.normalize("NFKC", text))


def _standalone_numbers(text: str) -> list[str]:
    return re.findall(
        r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*(?![A-Za-z0-9])",
        unicodedata.normalize("NFKC", text),
    )


def _strip_ws(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _is_eu_number_locale(locale_hint: str | None) -> bool:
    norm = _normalize_locale(locale_hint)
    if norm is None:
        return False
    return norm == "eu" or norm in _EU_LANG_CODES or norm.startswith(_EU_NUMBER_PREFIXES)


def _locale_date_order(locale_hint: str | None) -> str | None:
    norm = _normalize_locale(locale_hint)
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


def _parse_decimal_value(
    raw: str | float | int | Decimal,
    locale_hint: str | None = None,
) -> Decimal | None:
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
    if _is_eu_number_locale(locale_hint):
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


def _extract_token_decimal(
    cited_tokens: list[PageToken],
    locale_hint: str | None,
) -> Decimal | None:
    joined_spaced = " ".join(t.text for t in cited_tokens)
    joined_compact = "".join(t.text for t in cited_tokens)
    for candidate_str in (
        joined_spaced,
        joined_compact,
        joined_spaced.rstrip(",;:"),
        joined_compact.rstrip(",;:"),
    ):
        parsed = _parse_decimal_value(candidate_str, locale_hint=locale_hint)
        if parsed is not None:
            return parsed
        if candidate_str.endswith("."):
            parsed = _parse_decimal_value(candidate_str[:-1], locale_hint=locale_hint)
            if parsed is not None:
                return parsed
    return None


def _has_conflicting_currency(
    cited_tokens: list[PageToken],
    source_quote: str,
    expected_currency: str | None,
) -> bool:
    if not expected_currency:
        return False
    code = expected_currency.strip().upper()
    combined = f"{' '.join(t.text for t in cited_tokens)} {source_quote}"
    for symbol, allowed_codes in _SYMBOL_CURRENCY_MAP.items():
        if symbol in combined and code not in allowed_codes:
            return True

    found_codes: set[str] = set()
    found_codes.update(m.upper() for m in _GLUED_PREFIX_RE.findall(combined))
    found_codes.update(m.upper() for m in _GLUED_SUFFIX_RE.findall(combined))
    for tok in _SPACED_NUMERIC_PREFIX_RE.findall(combined):
        upper_tok = tok.upper()
        if upper_tok in _ISO_CURRENCY_CODES or upper_tok in _CONTEXT_ONLY_ISO_CODES:
            found_codes.add(upper_tok)
    for tok in _UPPER_ISO_TOKEN_RE.findall(combined):
        if tok in _STANDALONE_ISO_CODES:
            found_codes.add(tok)

    return any(found != code for found in found_codes)


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _parse_date_with_ambiguity(
    raw: str,
    locale_hint: str | None,
) -> tuple[date | None, bool]:
    s = _normalize_display_text(raw).strip().rstrip(",;.")
    if not s:
        return None, False

    iso_match = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", s)
    if iso_match:
        y, m, d = int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3))
        return _safe_date(y, m, d), False

    dmy_name = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?[\s\-./]+([A-Za-z]+)[\s,\-./]+(\d{4})", s)
    if dmy_name:
        day = int(dmy_name.group(1))
        month = _MONTH_NAMES.get(dmy_name.group(2).lower())
        year = int(dmy_name.group(3))
        if month is not None:
            return _safe_date(year, month, day), False

    mdy_name = re.fullmatch(r"([A-Za-z]+)[.\s\-/]+(\d{1,2})(?:st|nd|rd|th)?[\s,.\-/]+(\d{4})", s)
    if mdy_name:
        month = _MONTH_NAMES.get(mdy_name.group(1).lower())
        day = int(mdy_name.group(2))
        year = int(mdy_name.group(3))
        if month is not None:
            return _safe_date(year, month, day), False

    ymd_name = re.fullmatch(r"(\d{4})[\s\-./]+([A-Za-z]+)[\s\-./]+(\d{1,2})", s)
    if ymd_name:
        year = int(ymd_name.group(1))
        month = _MONTH_NAMES.get(ymd_name.group(2).lower())
        day = int(ymd_name.group(3))
        if month is not None:
            return _safe_date(year, month, day), False

    num_match = re.fullmatch(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})", s)
    if num_match:
        a = int(num_match.group(1))
        b = int(num_match.group(2))
        y = int(num_match.group(3))

        if 1 <= a <= 12 and 1 <= b <= 12:
            if a == b:
                return _safe_date(y, a, b), False
            order = _locale_date_order(locale_hint)
            if order == "MDY":
                return _safe_date(y, a, b), False
            if order == "DMY":
                return _safe_date(y, b, a), False
            return None, True

        if a > 12 and 1 <= b <= 12:
            return _safe_date(y, b, a), False
        if b > 12 and 1 <= a <= 12:
            return _safe_date(y, a, b), False

    return None, False


def _resolve_tokens(
    page_tokens: dict[str, PageToken],
    token_ids: list[str],
) -> list[PageToken] | None:
    resolved: list[PageToken] = []
    for tid in dict.fromkeys(token_ids):
        tok = page_tokens.get(tid)
        if tok is None:
            return None
        resolved.append(tok)
    return resolved


def _check_source_quote(
    page: ParsedPage,
    cited_tokens: list[PageToken],
    bbox: BBoxNorm,
    source_quote: str,
) -> tuple[bool, float]:
    norm_quote = _normalize_text(source_quote)
    norm_quote_compact = _strip_ws(norm_quote)
    if not norm_quote or not norm_quote_compact:
        return False, 0.0

    cited_spaced = _normalize_text(" ".join(t.text for t in cited_tokens))
    cited_compact = _strip_ws(_normalize_text("".join(t.text for t in cited_tokens)))

    if norm_quote in cited_spaced or norm_quote_compact in cited_compact:
        return True, 100.0

    padded = tokens_in_padded_box(page, bbox, eps=DEFAULT_PADDED_BOX_EPS)
    padded_spaced = _normalize_text(" ".join(t.text for t in padded))
    padded_compact = _strip_ws(_normalize_text("".join(t.text for t in padded)))

    if (cited_spaced in norm_quote or (cited_compact and cited_compact in norm_quote_compact)) and (
        norm_quote in padded_spaced or norm_quote_compact in padded_compact
    ):
        return True, 100.0

    if page.ocr_used:
        score = float(fuzz.ratio(norm_quote, cited_spaced))
        if score >= _FUZZY_MIN_SCORE:
            return True, score
        return False, score

    return False, 0.0


def _matches_scale_keywords(scale_factor: int, text: str) -> bool:
    alpha_keywords = _SCALE_ALPHA_KEYWORDS.get(scale_factor)
    if alpha_keywords is None:
        return False
    alpha_words = set(re.findall(r"[a-z]+", text))
    if alpha_words & alpha_keywords:
        return True
    return scale_factor == 1_000 and bool(_THOUSAND_ZERO_HEADER_RE.search(text))


def _verify_scale_citation(
    candidate: FieldCandidate,
    pages_by_num: dict[int, ParsedPage],
    tokens_by_page: dict[int, dict[str, PageToken]],
) -> RejectedField | None:
    if candidate.scale_factor == 1:
        return None

    if candidate.scale_factor not in _SCALE_ALPHA_KEYWORDS:
        return _reject(
            candidate,
            ReasonCode.SCALE_UNVERIFIED,
            f"Unsupported scale_factor: {candidate.scale_factor}",
        )

    sc = candidate.scale_citation
    if (
        sc is None
        or sc.page_num not in pages_by_num
        or sc.page_num not in tokens_by_page
        or not sc.token_ids
    ):
        return _reject(
            candidate,
            ReasonCode.SCALE_UNVERIFIED,
            "Missing or invalid scale_citation for non-unit scale_factor",
        )

    scale_page = pages_by_num[sc.page_num]
    scale_tokens = _resolve_tokens(tokens_by_page[sc.page_num], sc.token_ids)
    if scale_tokens is None:
        return _reject(
            candidate,
            ReasonCode.SCALE_UNVERIFIED,
            "scale_citation references unknown token_ids",
        )

    if _is_low_ocr_confidence(scale_page):
        return _reject(
            candidate,
            ReasonCode.OCR_LOW_CONFIDENCE,
            (
                f"OCR confidence {scale_page.ocr_confidence} below "
                f"{_LOW_OCR_CONFIDENCE} on scale_citation page"
            ),
        )

    scale_bbox = union_bbox([t.bbox_norm for t in scale_tokens])
    quote_ok, _ = _check_source_quote(
        scale_page,
        scale_tokens,
        scale_bbox,
        sc.source_quote,
    )
    if not quote_ok:
        return _reject(
            candidate,
            ReasonCode.SCALE_UNVERIFIED,
            "scale_citation source_quote is empty or does not match cited scale tokens",
        )

    joined = _normalize_text(" ".join(t.text for t in scale_tokens))
    if not _matches_scale_keywords(candidate.scale_factor, joined):
        return _reject(
            candidate,
            ReasonCode.SCALE_UNVERIFIED,
            f"Cited scale tokens {joined!r} do not match scale_factor={candidate.scale_factor}",
        )

    return None


def _reject(
    candidate: FieldCandidate,
    reason_code: ReasonCode,
    reason_detail: str,
) -> RejectedField:
    return RejectedField(
        field_path=candidate.field_path,
        proposed_value=candidate.value,
        proposed_citation=candidate.citation,
        reason_code=reason_code,
        reason_detail=reason_detail,
    )


def _verified(
    candidate: FieldCandidate,
    *,
    value_raw: str,
    value_normalized: NormalizedNumeric | str,
    currency: str | None,
    scale_factor: int,
    page_num: int,
    token_ids: list[str],
    bbox_norm: BBoxNorm,
    source_quote: str,
    match_method: Literal["exact", "normalized", "ocr_fuzzy"],
    match_score: float,
) -> VerifiedField:
    return VerifiedField(
        field_path=candidate.field_path,
        value_raw=value_raw,
        value_normalized=value_normalized,
        value_type=candidate.value_type,
        currency=currency,
        scale_factor=scale_factor,
        page_num=page_num,
        token_ids=list(token_ids),
        bbox_norm=bbox_norm,
        source_quote=source_quote,
        match_method=match_method,
        match_score=match_score,
    )


def _is_low_ocr_confidence(page: ParsedPage) -> bool:
    return page.ocr_used and (
        page.ocr_confidence is None or page.ocr_confidence < _LOW_OCR_CONFIDENCE
    )


def _validate_candidate(
    candidate: FieldCandidate,
    locale_hint: str | None,
) -> _ValidatedCandidate | RejectedField:
    if candidate.status == "refused":
        return _reject(
            candidate,
            ReasonCode.LLM_REFUSED,
            candidate.refusal_reason or "Extractor refused field",
        )

    if candidate.status not in _VALID_STATUSES:
        return _reject(
            candidate,
            ReasonCode.SCHEMA_INVALID,
            f"Unsupported status: {candidate.status!r}",
        )

    if candidate.value_type not in VALID_VALUE_TYPES:
        return _reject(
            candidate,
            ReasonCode.SCHEMA_INVALID,
            f"Unsupported value_type: {candidate.value_type!r}",
        )

    if candidate.value is None or isinstance(candidate.value, bool):
        return _reject(
            candidate,
            ReasonCode.SCHEMA_INVALID,
            "Extracted field is missing a valid value",
        )

    if isinstance(candidate.value, str) and not candidate.value.strip():
        return _reject(
            candidate,
            ReasonCode.SCHEMA_INVALID,
            "Extracted string value cannot be empty",
        )

    if candidate.scale_factor < 1:
        return _reject(
            candidate,
            ReasonCode.SCHEMA_INVALID,
            f"scale_factor must be >= 1, got {candidate.scale_factor}",
        )

    if candidate.scale_factor != 1 and candidate.value_type not in ("number", "currency"):
        return _reject(
            candidate,
            ReasonCode.SCHEMA_INVALID,
            f"scale_factor != 1 is invalid for {candidate.value_type}",
        )

    norm_currency: str | None = None
    if candidate.currency is not None:
        if candidate.value_type not in ("number", "currency"):
            return _reject(
                candidate,
                ReasonCode.SCHEMA_INVALID,
                f"currency is invalid for value_type={candidate.value_type!r}",
            )
        stripped_curr = candidate.currency.strip().upper()
        if len(stripped_curr) != 3 or not stripped_curr.isascii() or not stripped_curr.isalpha():
            return _reject(
                candidate,
                ReasonCode.SCHEMA_INVALID,
                f"Invalid currency code: {candidate.currency!r}",
            )
        norm_currency = stripped_curr

    cand_dec: Decimal | None = None
    if candidate.value_type in ("number", "currency"):
        cand_dec = _parse_decimal_value(candidate.value, locale_hint=locale_hint)
        if cand_dec is None:
            return _reject(
                candidate,
                ReasonCode.SCHEMA_INVALID,
                f"Invalid numeric value for {candidate.value_type}: {candidate.value!r}",
            )

    cand_date: date | None = None
    cand_date_ambig = False
    if candidate.value_type == "date":
        if not isinstance(candidate.value, str):
            return _reject(
                candidate,
                ReasonCode.SCHEMA_INVALID,
                "Date candidate value must be a string",
            )
        cand_date, cand_date_ambig = _parse_date_with_ambiguity(candidate.value, locale_hint)
        if cand_date is None and not cand_date_ambig:
            return _reject(
                candidate,
                ReasonCode.SCHEMA_INVALID,
                f"Unparseable date value: {candidate.value!r}",
            )

    return _ValidatedCandidate(
        norm_currency=norm_currency,
        cand_dec=cand_dec,
        cand_date=cand_date,
        cand_date_ambig=cand_date_ambig,
    )


def _verify_numeric_candidate(
    candidate: FieldCandidate,
    citation: TokenCitation,
    cand_dec: Decimal,
    norm_currency: str | None,
    cited_tokens: list[PageToken],
    bbox_norm: BBoxNorm,
    pages_by_num: dict[int, ParsedPage],
    tokens_by_page: dict[int, dict[str, PageToken]],
    locale_hint: str | None,
) -> VerifiedField | RejectedField:
    cited_raw = " ".join(t.text for t in cited_tokens)
    value_raw = str(candidate.value)
    token_dec = _extract_token_decimal(cited_tokens, locale_hint=locale_hint)
    if token_dec is None or token_dec != cand_dec:
        return _reject(
            candidate,
            ReasonCode.VALUE_MISMATCH,
            f"Numeric value {cand_dec} does not match cited tokens {cited_raw!r}",
        )

    quote_dec = _parse_decimal_value(citation.source_quote, locale_hint=locale_hint)
    if quote_dec is not None and quote_dec != cand_dec:
        return _reject(
            candidate,
            ReasonCode.VALUE_MISMATCH,
            f"Numeric value {cand_dec} conflicts with source_quote {citation.source_quote!r}",
        )

    if norm_currency is not None and _has_conflicting_currency(
        cited_tokens, citation.source_quote, norm_currency
    ):
        return _reject(
            candidate,
            ReasonCode.VALUE_MISMATCH,
            f"Currency {norm_currency} conflicts with cited tokens or source_quote",
        )

    scale_rejection = _verify_scale_citation(candidate, pages_by_num, tokens_by_page)
    if scale_rejection is not None:
        return scale_rejection

    scaled_val = cand_dec * Decimal(candidate.scale_factor)
    minor_units = int((scaled_val * Decimal(100)).to_integral_value())
    match_method: Literal["exact", "normalized"] = (
        "exact" if value_raw.strip() == cited_raw.strip() else "normalized"
    )
    return _verified(
        candidate,
        value_raw=value_raw,
        value_normalized=NormalizedNumeric(
            amount_minor_units=minor_units,
            currency=norm_currency,
            scale_factor=candidate.scale_factor,
            raw_numeric=str(cand_dec),
        ),
        currency=norm_currency,
        scale_factor=candidate.scale_factor,
        page_num=citation.page_num,
        token_ids=[t.token_id for t in cited_tokens],
        bbox_norm=bbox_norm,
        source_quote=citation.source_quote,
        match_method=match_method,
        match_score=100.0,
    )


def _verify_date_candidate(
    candidate: FieldCandidate,
    citation: TokenCitation,
    cand_date: date | None,
    cand_date_ambig: bool,
    cited_tokens: list[PageToken],
    bbox_norm: BBoxNorm,
    locale_hint: str | None,
) -> VerifiedField | RejectedField:
    cited_raw = " ".join(t.text for t in cited_tokens)
    cited_compact = "".join(t.text for t in cited_tokens)
    value_raw = str(candidate.value)

    tok_date, tok_ambig = _parse_date_with_ambiguity(cited_raw, locale_hint)
    if tok_date is None and not tok_ambig and cited_compact != cited_raw:
        tok_date, tok_ambig = _parse_date_with_ambiguity(cited_compact, locale_hint)

    if tok_ambig or cand_date_ambig:
        return _reject(
            candidate,
            ReasonCode.DATE_AMBIGUOUS,
            f"Ambiguous date {cited_raw!r} without unambiguous locale_hint",
        )
    if tok_date is None or cand_date is None or tok_date != cand_date:
        return _reject(
            candidate,
            ReasonCode.VALUE_MISMATCH,
            f"Date value {value_raw!r} does not match cited tokens {cited_raw!r}",
        )
    match_method: Literal["exact", "normalized"] = (
        "exact" if value_raw.strip() == cited_raw.strip() else "normalized"
    )
    return _verified(
        candidate,
        value_raw=value_raw,
        value_normalized=cand_date.isoformat(),
        currency=None,
        scale_factor=1,
        page_num=citation.page_num,
        token_ids=[t.token_id for t in cited_tokens],
        bbox_norm=bbox_norm,
        source_quote=citation.source_quote,
        match_method=match_method,
        match_score=100.0,
    )


def _verify_string_candidate(
    candidate: FieldCandidate,
    citation: TokenCitation,
    page: ParsedPage,
    cited_tokens: list[PageToken],
    bbox_norm: BBoxNorm,
) -> VerifiedField | RejectedField:
    cited_raw = " ".join(t.text for t in cited_tokens)
    cited_compact_raw = "".join(t.text for t in cited_tokens)
    value_raw = str(candidate.value)

    norm_cand = _normalize_text(value_raw)
    norm_cand_compact = _strip_ws(norm_cand)
    norm_cited = _normalize_text(cited_raw)
    norm_cited_compact = _strip_ws(_normalize_text(cited_compact_raw))
    display_norm_cand = _normalize_display_text(value_raw)
    token_ids = [t.token_id for t in cited_tokens]

    def _emit_string(
        method: Literal["exact", "normalized", "ocr_fuzzy"],
        score: float,
    ) -> VerifiedField:
        return _verified(
            candidate,
            value_raw=value_raw,
            value_normalized=display_norm_cand,
            currency=None,
            scale_factor=1,
            page_num=citation.page_num,
            token_ids=token_ids,
            bbox_norm=bbox_norm,
            source_quote=citation.source_quote,
            match_method=method,
            match_score=score,
        )

    if value_raw.strip() == cited_raw.strip() or value_raw.strip() in cited_raw:
        return _emit_string("exact", 100.0)

    if (
        norm_cand
        and norm_cand_compact
        and (norm_cand in norm_cited or norm_cand_compact in norm_cited_compact)
    ):
        return _emit_string("normalized", 100.0)

    if page.ocr_used:
        cand_digits = _digits_only(norm_cand)
        cited_digits = _digits_only(norm_cited)
        digits_ok = not cand_digits or cand_digits == cited_digits
        standalone_ok = _standalone_numbers(norm_cand) == _standalone_numbers(norm_cited)
        fuzzy_score = float(fuzz.ratio(norm_cand, norm_cited))
        if digits_ok and standalone_ok and fuzzy_score >= _FUZZY_MIN_SCORE:
            return _emit_string("ocr_fuzzy", round(fuzzy_score, 2))

    if _is_low_ocr_confidence(page):
        return _reject(
            candidate,
            ReasonCode.OCR_LOW_CONFIDENCE,
            f"Low OCR confidence ({page.ocr_confidence}) prevented string match",
        )

    return _reject(
        candidate,
        ReasonCode.VALUE_MISMATCH,
        f"String value {value_raw!r} does not match cited tokens {cited_raw!r}",
    )


def _verify_candidate(
    parsed_doc: ParsedDocument,
    pages_by_num: dict[int, ParsedPage],
    tokens_by_page: dict[int, dict[str, PageToken]],
    candidate: FieldCandidate,
    locale_hint: str | None,
) -> VerifiedField | RejectedField:
    validated = _validate_candidate(candidate, locale_hint)
    if isinstance(validated, RejectedField):
        return validated

    citation = candidate.citation
    if (
        citation is None
        or citation.page_num < 1
        or citation.page_num > parsed_doc.page_count
        or citation.page_num not in pages_by_num
        or citation.page_num not in tokens_by_page
        or not citation.token_ids
    ):
        return _reject(
            candidate,
            ReasonCode.NO_CITATION,
            "Missing citation, empty token_ids, or page_num out of document bounds",
        )

    page = pages_by_num[citation.page_num]
    cited_tokens = _resolve_tokens(tokens_by_page[citation.page_num], citation.token_ids)
    if cited_tokens is None:
        return _reject(
            candidate,
            ReasonCode.TOKEN_MISMATCH,
            f"Citation references unknown token_ids on page {citation.page_num}",
        )

    bbox_norm = union_bbox([t.bbox_norm for t in cited_tokens])
    quote_ok, quote_score = _check_source_quote(
        page, cited_tokens, bbox_norm, citation.source_quote
    )
    if not quote_ok:
        if _is_low_ocr_confidence(page) and quote_score >= _LOW_CONF_QUOTE_FLOOR:
            return _reject(
                candidate,
                ReasonCode.OCR_LOW_CONFIDENCE,
                (
                    f"Low OCR confidence ({page.ocr_confidence}) "
                    f"with partial quote match ({quote_score:.1f})"
                ),
            )
        return _reject(
            candidate,
            ReasonCode.TOKEN_MISMATCH,
            "Cited tokens do not match citation source_quote",
        )

    if _is_low_ocr_confidence(page) and candidate.value_type in ("number", "currency", "date"):
        return _reject(
            candidate,
            ReasonCode.OCR_LOW_CONFIDENCE,
            (
                f"OCR confidence {page.ocr_confidence} below {_LOW_OCR_CONFIDENCE} "
                f"for {candidate.value_type}"
            ),
        )

    if validated.cand_dec is not None:
        return _verify_numeric_candidate(
            candidate=candidate,
            citation=citation,
            cand_dec=validated.cand_dec,
            norm_currency=validated.norm_currency,
            cited_tokens=cited_tokens,
            bbox_norm=bbox_norm,
            pages_by_num=pages_by_num,
            tokens_by_page=tokens_by_page,
            locale_hint=locale_hint,
        )

    if candidate.value_type == "date":
        return _verify_date_candidate(
            candidate=candidate,
            citation=citation,
            cand_date=validated.cand_date,
            cand_date_ambig=validated.cand_date_ambig,
            cited_tokens=cited_tokens,
            bbox_norm=bbox_norm,
            locale_hint=locale_hint,
        )

    return _verify_string_candidate(
        candidate=candidate,
        citation=citation,
        page=page,
        cited_tokens=cited_tokens,
        bbox_norm=bbox_norm,
    )


def verify_extraction(
    parsed_doc: ParsedDocument,
    candidates: list[FieldCandidate],
    locale_hint: str | None = None,
) -> VerificationReport:
    """Deterministically verify extracted field candidates against parsed document tokens."""
    pages_by_num = {page.page_num: page for page in parsed_doc.pages}
    tokens_by_page = {
        page.page_num: {token.token_id: token for token in page.tokens} for page in parsed_doc.pages
    }

    verified: list[VerifiedField] = []
    rejected: list[RejectedField] = []

    for candidate in candidates:
        outcome = _verify_candidate(
            parsed_doc=parsed_doc,
            pages_by_num=pages_by_num,
            tokens_by_page=tokens_by_page,
            candidate=candidate,
            locale_hint=locale_hint,
        )
        if isinstance(outcome, VerifiedField):
            verified.append(outcome)
        else:
            rejected.append(outcome)

    return VerificationReport(verified=verified, rejected=rejected)
