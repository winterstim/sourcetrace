"""Document parsing, tokenization, and deterministic citation verification."""

from core_verify.html_split import DEFAULT_HTML_PAGE_MAX_CHARS
from core_verify.labels import FieldLabels
from core_verify.models import (
    BBoxNorm,
    DocumentParseError,
    FieldCandidate,
    NormalizedNumeric,
    PageToken,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    RejectedField,
    TableLayout,
    TokenCitation,
    ValueType,
    VerificationReport,
    VerifiedField,
    validate_doc_id,
)
from core_verify.parser import parse_document
from core_verify.period_dates import DocumentPeriod, document_period, normalize_form
from core_verify.periods import CellRank, judge_citation
from core_verify.tokens import (
    compute_tokens_sha256,
    default_cache_dir,
    format_page_tokens,
    make_token_id,
    read_cached_document,
    tokens_in_padded_box,
    union_bbox,
    write_cached_document,
)
from core_verify.verifier import verify_extraction, verify_extraction_with_scale_guard

# Version of the checks that decide whether a cited value is accepted. Bump it whenever a guard
# changes what verifies, so that stored results made under older rules are not reused.
GUARD_VERSION = "2026.12.12-12"

__all__ = [
    "DEFAULT_HTML_PAGE_MAX_CHARS",
    "GUARD_VERSION",
    "BBoxNorm",
    "CellRank",
    "DocumentParseError",
    "DocumentPeriod",
    "FieldCandidate",
    "FieldLabels",
    "NormalizedNumeric",
    "PageToken",
    "ParsedDocument",
    "ParsedPage",
    "ReasonCode",
    "RejectedField",
    "TableLayout",
    "TokenCitation",
    "ValueType",
    "VerificationReport",
    "VerifiedField",
    "compute_tokens_sha256",
    "default_cache_dir",
    "document_period",
    "format_page_tokens",
    "judge_citation",
    "make_token_id",
    "normalize_form",
    "parse_document",
    "read_cached_document",
    "tokens_in_padded_box",
    "union_bbox",
    "validate_doc_id",
    "verify_extraction",
    "verify_extraction_with_scale_guard",
    "write_cached_document",
]
