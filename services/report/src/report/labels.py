"""Plain-language labels for the public site: document titles, captions and reason codes."""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from pydantic import JsonValue

from report.models import Fact

_COMPANY_FIELDS = ("company_name", "vendor_name")
_PERIOD_FIELDS = ("filing_date", "issue_date", "period_end")
_ACRONYMS = frozenset({"sec", "cik", "pdf", "html", "usd"})
_PERIOD_PHRASES = {
    "filing_date": "filed",
    "issue_date": "issued",
    "period_end": "period ending",
}

METADATA_SOURCE_LABEL = "from SEC EDGAR metadata"

SOURCE_LABELS = {
    "extract": "Document extraction",
    "clean_reconcile": "Ledger cleaning",
}
LINE_HIGHLIGHT_LABEL = "line-level highlight"
LINE_HIGHLIGHT_NOTE = (
    "Values marked as a line-level highlight are located to the line that contains them; "
    "the box covers the whole line, not the number alone."
)
REASON_LABELS = {
    "NO_CITATION": "The model gave no location on the page",
    "TOKEN_MISMATCH": "The cited words were not found where the model said",
    "VALUE_MISMATCH": "The value did not match the cited words",
    "PERIOD_MISMATCH": "Cited column is not the reporting period",
    "SEGMENT_MISMATCH": "Cited column is a segment, not the total",
    "LABEL_MISMATCH": "Cited row does not name the field",
    "SCOPE_MISMATCH": "Cited sentence limits the amount to part of the whole",
    "DATE_AMBIGUOUS": "The date could be read more than one way",
    "OCR_LOW_CONFIDENCE": "The scan was too hard to read reliably",
    "SCALE_UNVERIFIED": "The units of the table (thousands, millions) could not be confirmed",
    "LLM_REFUSED": "The model declined to answer",
    "LLM_ERROR": "The model service failed",
    "SCHEMA_INVALID": "The answer did not fit the expected form",
    "CITATION_STALE": "The stored location no longer matches the page; to be extracted again",
    "PARSE_ERROR": "The row could not be read",
    "MISSING_REQUIRED_FIELD": "A required column was empty",
    "INVALID_DATE": "The date was not valid",
    "INVALID_CURRENCY": "The currency was not recognised",
    "INVALID_AMOUNT": "The amount was not a valid number",
    "SCHEMA_TYPE_ERROR": "A column had the wrong type of data",
    "NO_REGISTRY_MATCH": "No company in the registry matched the name",
    "AMBIGUOUS_MATCH_UNRESOLVED": "Several companies matched and none could be chosen",
}


_FIELD_LABELS = {"cash_equivalents": "Cash and cash equivalents"}

_NAME_KEEP = frozenset(
    {"NVIDIA", "IBM", "AMD", "PLC", "LLC", "LP", "LLP", "NV", "SA", "AG", "SE", "ASML", "TSMC"}
    | {"USA", "US", "UK", "HP", "SAP", "BP", "CVS", "AT&T", "3M", "GE", "UPS", "EA", "TJX"}
)
_NAME_SUFFIX = {
    "INC": "Inc.",
    "INC.": "Inc.",
    "CORP": "Corp.",
    "CORP.": "Corp.",
    "CO": "Co.",
    "CO.": "Co.",
    "LTD": "Ltd",
    "LTD.": "Ltd",
    "CORPORATION": "Corporation",
    "COMPANY": "Company",
    "HOLDINGS": "Holdings",
    "GROUP": "Group",
}


def _name_word(word: str) -> str:
    core = word.rstrip(",")
    comma = word[len(core) :]
    upper = core.upper()
    if upper in _NAME_KEEP:
        return upper + comma
    if upper in _NAME_SUFFIX:
        return _NAME_SUFFIX[upper] + comma
    if not any(ch in "AEIOUY" for ch in upper) and any(ch.isalpha() for ch in upper):
        return upper + comma
    if any(ch.isdigit() for ch in core):
        return core + comma
    return "-".join(part[:1].upper() + part[1:].lower() for part in core.split("-")) + comma


def display_company(name: str) -> str:
    """Title-case an all-capitals registry name (`APPLE INC` -> `Apple Inc.`).

    Names that already mix cases are left alone, and well-known acronyms and legal suffixes
    (NVIDIA, PLC, LLC) keep their capitals. Stored values are never changed, only the display.
    """
    text = name.strip()
    if not text or text != text.upper() or not any(ch.isalpha() for ch in text):
        return text
    return " ".join(_name_word(word) for word in text.split())


def humanize(text: str) -> str:
    """`total_revenue` and `invoice.total` become `Total revenue` and `Invoice total`."""
    if text in _FIELD_LABELS:
        return _FIELD_LABELS[text]
    words = [
        word.upper() if word.lower() in _ACRONYMS else word
        for word in text.replace("_", " ").replace(".", " ").split()
    ]
    joined = " ".join(words)
    return joined[:1].upper() + joined[1:] if joined else text


def source_label(source_service: str) -> str:
    """Readable name of the service that produced a review item."""
    return SOURCE_LABELS.get(source_service, humanize(source_service))


def reason_label(reason_code: str) -> str:
    """Readable sentence for a machine reason code."""
    return REASON_LABELS.get(reason_code, humanize(reason_code.lower()))


def _first_value(facts: Sequence[Fact], paths: tuple[str, ...]) -> tuple[str, str] | None:
    for path in paths:
        for fact in facts:
            if fact.field_path == path and fact.value_raw.strip():
                return path, fact.value_raw.strip()
    return None


def document_title(
    doc_type: str, doc_id: str, facts: Sequence[Fact], *, form_type: str | None = None
) -> str:
    """Company name plus form and period when known, else the form label and a short id.

    ``form_type`` is the filing form recorded at ingest (10-K, 10-Q); it replaces the generic
    document-type label so two filings of one company can be told apart.
    """
    form = (form_type or "").strip() or humanize(doc_type)
    company = _first_value(facts, _COMPANY_FIELDS)
    period = _first_value(facts, _PERIOD_FIELDS)
    if company is None:
        return f"{form} {doc_id[:8]}"
    title = f"{display_company(company[1])} - {form}"
    if period is not None:
        title += f", {_PERIOD_PHRASES.get(period[0], 'dated')} {period[1]}"
    return title


_CURRENCY_SYMBOLS = {"USD": "$", "EUR": "\u20ac", "GBP": "\u00a3"}
_SCALE_WORDS = {1_000: "thousands", 1_000_000: "millions", 1_000_000_000: "billions"}
_MAGNITUDES = ((Decimal(10) ** 9, "billion"), (Decimal(10) ** 6, "million"))


@dataclass(slots=True, frozen=True)
class HumanValue:
    """A value as people read it: scaled with units, plus the figure as printed in the source."""

    display: str
    reported: str
    amount: Decimal | None = None
    scale: int | None = None


def _group(number: Decimal) -> str:
    """Thousands separators with a dot decimal, whatever the process locale is."""
    return format(number, ",f")


def _round(number: Decimal, places: int) -> Decimal:
    return number.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def _scale_words(scale: int) -> str:
    return _SCALE_WORDS.get(scale, f"units of {scale:,}")


def _numeric_parts(
    currency: str | None, normalized: JsonValue
) -> tuple[Decimal, int, str | None] | None:
    if not isinstance(normalized, dict):
        return None
    raw = normalized.get("raw_numeric")
    if not isinstance(raw, str):
        return None
    try:
        number = Decimal(raw)
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    factor = normalized.get("scale_factor", 1)
    scale = int(factor) if isinstance(factor, int | float) and not isinstance(factor, bool) else 1
    code = normalized.get("currency")
    unit = code if isinstance(code, str) and code else currency
    return number, max(scale, 1), unit


def human_value(value_raw: str, currency: str | None, normalized: JsonValue) -> HumanValue:
    """`$78.2 billion` plus `78,213 (in millions)` for a scaled number, one format for all.

    Text values (names, dates, ids) and numbers without a parsed amount come back unchanged.
    """
    parts = _numeric_parts(currency, normalized)
    if parts is None:
        return HumanValue(display=value_raw, reported="")
    number, scale, unit = parts
    amount = number * scale
    reported = _group(number) + (f" (in {_scale_words(scale)})" if scale > 1 else "")
    magnitude = abs(amount)
    prefix = ""
    if unit:
        prefix = _CURRENCY_SYMBOLS.get(unit, f"{unit} ")
    sign = "-" if amount < 0 else ""
    for size, word in _MAGNITUDES:
        if magnitude >= size:
            body = f"{_group(_round(magnitude / size, 1))} {word}"
            break
    else:
        places = max(-number.as_tuple().exponent, 0) if scale == 1 else 0  # type: ignore[operator]
        body = _group(_round(magnitude, places))
    return HumanValue(
        display=f"{sign}{prefix}{body}", reported=reported, amount=amount, scale=scale
    )


def scale_note(normalized: JsonValue) -> str:
    """A table scale such as `values in units of 1,000`, or empty when the scale is 1."""
    if isinstance(normalized, dict):
        factor = normalized.get("scale_factor")
        if isinstance(factor, int | float) and not isinstance(factor, bool) and factor > 1:
            return f"table scale x{int(factor):,}"
    return ""


def value_caption(
    title: str,
    field_path: str,
    value_raw: str,
    currency: str | None,
    normalized: JsonValue,
) -> str:
    """Caption naming the company, period, field, value with units, and the printed figure."""
    human = human_value(value_raw, currency, normalized)
    if human.reported:
        return f"{title} - {humanize(field_path)}: {human.display}; as read {human.reported}"
    details = [part for part in (currency or "", scale_note(normalized)) if part]
    suffix = f" ({', '.join(details)})" if details else ""
    return f"{title} - {humanize(field_path)}: {value_raw}{suffix}"
