"""Plain-language labels for the public site: document titles, captions and reason codes."""

from collections.abc import Sequence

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
    "DATE_AMBIGUOUS": "The date could be read more than one way",
    "OCR_LOW_CONFIDENCE": "The scan was too hard to read reliably",
    "SCALE_UNVERIFIED": "The units of the table (thousands, millions) could not be confirmed",
    "LLM_REFUSED": "The model declined to answer",
    "LLM_ERROR": "The model service failed",
    "SCHEMA_INVALID": "The answer did not fit the expected form",
    "PARSE_ERROR": "The row could not be read",
    "MISSING_REQUIRED_FIELD": "A required column was empty",
    "INVALID_DATE": "The date was not valid",
    "INVALID_CURRENCY": "The currency was not recognised",
    "INVALID_AMOUNT": "The amount was not a valid number",
    "SCHEMA_TYPE_ERROR": "A column had the wrong type of data",
    "NO_REGISTRY_MATCH": "No company in the registry matched the name",
    "AMBIGUOUS_MATCH_UNRESOLVED": "Several companies matched and none could be chosen",
}


def humanize(text: str) -> str:
    """`total_revenue` and `invoice.total` become `Total revenue` and `Invoice total`."""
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
    title = f"{company[1]} - {form}"
    if period is not None:
        title += f", {_PERIOD_PHRASES.get(period[0], 'dated')} {period[1]}"
    return title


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
    """Caption naming the company, period, field, value, currency and table scale."""
    details = [part for part in (currency or "", scale_note(normalized)) if part]
    suffix = f" ({', '.join(details)})" if details else ""
    return f"{title} - {humanize(field_path)}: {value_raw}{suffix}"
