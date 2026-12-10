import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

SourceName = Literal["sec_edgar", "companies_house"]
Jurisdiction = Literal["US", "UK"]
SyncStatusValue = Literal["running", "completed", "partial", "failed"]

_ACCN_RE = re.compile(r"^\d{10}-\d{2}-\d{6}$", re.ASCII)
_CH_NUM_RE = re.compile(r"^(?:\d{1,8}|[A-Z]{2}\d{6})$", re.ASCII)
_NON_WORD_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

_SUFFIX_SEQUENCES: tuple[tuple[str, ...], ...] = (
    ("public", "limited", "company"),
    ("limited", "liability", "company"),
    ("limited", "liability", "partnership"),
    ("limited", "partnership"),
    ("p", "l", "c"),
    ("l", "l", "c"),
    ("l", "l", "p"),
    ("l", "p"),
    ("n", "v"),
    ("b", "v"),
    ("s", "a"),
    ("incorporated",),
    ("incorporation",),
    ("corporation",),
    ("company",),
    ("limited",),
    ("plc",),
    ("inc",),
    ("corp",),
    ("ltd",),
    ("llc",),
    ("llp",),
    ("lp",),
    ("co",),
    ("gmbh",),
    ("ag",),
    ("sa",),
    ("nv",),
    ("bv",),
)


class RegistrySyncError(RuntimeError):
    """Base error for registry-sync failures."""


class MissingCredentialError(RegistrySyncError):
    """Raised before network calls when a required source credential is unset."""

    def __init__(self, env_var: str) -> None:
        super().__init__(f"Missing required environment variable: {env_var}")
        self.env_var = env_var


class ResponseSizeExceededError(RegistrySyncError):
    """Raised when an upstream response exceeds the configured byte limit."""


class PayloadValidationError(RegistrySyncError):
    """Raised when an upstream payload fails allowlist schema validation."""


class UnsafeSourceUrlError(RegistrySyncError):
    """Raised when a source URL fails HTTPS or host allowlist validation."""


def _strip_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def normalize_company_name(name: str) -> str:
    """Normalize a legal company name deterministically for matching."""
    text = unicodedata.normalize("NFKC", name).casefold()
    text = text.replace("'", "").replace("\u2019", "")
    text = text.replace("&", " and ")
    text = text.replace("_", " ")
    text = _NON_WORD_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if not text:
        return ""

    tokens = text.split(" ")
    while tokens:
        stripped = False
        for suffix in _SUFFIX_SEQUENCES:
            suffix_len = len(suffix)
            if len(tokens) > suffix_len and tuple(tokens[-suffix_len:]) == suffix:
                tokens = tokens[:-suffix_len]
                stripped = True
                break
        if not stripped:
            break
    return " ".join(tokens)


def normalize_cik(raw_cik: int | str) -> str:
    """Validate and zero-pad an SEC CIK to 10 ASCII digits."""
    if isinstance(raw_cik, bool):
        raise ValueError("CIK cannot be a boolean")
    if isinstance(raw_cik, int):
        if raw_cik <= 0:
            raise ValueError("CIK must be positive")
        digits = str(raw_cik)
    else:
        cleaned = raw_cik.strip().upper()
        if cleaned.startswith("CIK"):
            cleaned = cleaned[3:].strip()
        if not cleaned.isascii() or not cleaned.isdigit():
            raise ValueError(f"Invalid CIK format: {raw_cik!r}")
        if int(cleaned) <= 0:
            raise ValueError("CIK must be positive")
        digits = cleaned
    if len(digits) > 10:
        raise ValueError(f"CIK exceeds 10 digits: {raw_cik!r}")
    return digits.zfill(10)


def normalize_company_number(raw_number: str) -> str:
    """Validate and normalize a UK Companies House registration number."""
    cleaned = raw_number.strip().upper()
    if not _CH_NUM_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid UK company number: {raw_number!r}")
    if cleaned.isdigit():
        if int(cleaned) <= 0:
            raise ValueError(f"Invalid UK company number: {raw_number!r}")
        return cleaned.zfill(8)
    return cleaned


def validate_accession_number(accn: str) -> str:
    """Validate a canonical SEC EDGAR accession number (##########-##-######)."""
    cleaned = accn.strip()
    if not _ACCN_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid SEC accession number: {accn!r}")
    return cleaned


def validate_source_url(url: str, allowed_hosts: frozenset[str]) -> str:
    """Validate that a source URL uses HTTPS, an allowlisted host, and no credentials."""
    parsed = urlsplit(url.strip())
    if parsed.scheme != "https":
        raise UnsafeSourceUrlError(f"Source URL must use https: {url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeSourceUrlError("Source URL must not contain embedded credentials")
    if not parsed.hostname or parsed.hostname.lower() not in allowed_hosts:
        raise UnsafeSourceUrlError(f"Source URL host is not allowlisted: {parsed.hostname!r}")
    return url.strip()


class EdgarFactItem(BaseModel):
    """Allowlisted XBRL fact observation from SEC EDGAR companyfacts."""

    model_config = ConfigDict(extra="ignore")

    val: Decimal
    accn: str
    form: str
    filed: date
    start: date | None = None
    end: date
    fy: int | None = None
    fp: str | None = None

    @field_validator("val")
    @classmethod
    def _validate_finite_val(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("Fact value must be finite")
        return value

    @field_validator("accn")
    @classmethod
    def _validate_accn(cls, value: str) -> str:
        return validate_accession_number(value)

    @field_validator("form")
    @classmethod
    def _validate_form(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Fact form must not be empty")
        return cleaned

    @field_validator("fp")
    @classmethod
    def _clean_fp(cls, value: str | None) -> str | None:
        return _strip_optional_text(value)


class EdgarConceptPayload(BaseModel):
    """Allowlisted XBRL concept units container from SEC EDGAR companyfacts."""

    model_config = ConfigDict(extra="ignore")

    units: dict[str, list[EdgarFactItem]] = Field(default_factory=dict)


class EdgarCompanyFactsEnvelope(BaseModel):
    """Allowlisted top-level envelope from SEC EDGAR companyfacts."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    cik: int | str
    entity_name: str = Field(alias="entityName")
    facts: dict[str, dict[str, object]] = Field(default_factory=dict)

    @field_validator("cik")
    @classmethod
    def _validate_cik(cls, value: int | str) -> str:
        return normalize_cik(value)

    @field_validator("entity_name")
    @classmethod
    def _validate_entity_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("entityName must not be empty")
        return cleaned

    @field_validator("facts", mode="before")
    @classmethod
    def _coerce_none_facts(cls, value: object) -> object:
        return {} if value is None else value


class CompaniesHouseAddressDTO(BaseModel):
    """Allowlisted non-PII registered office location fields from Companies House."""

    model_config = ConfigDict(extra="ignore")

    country: str | None = None
    locality: str | None = None

    @field_validator("country", "locality")
    @classmethod
    def _clean_location(cls, value: str | None) -> str | None:
        return _strip_optional_text(value)


class CompaniesHouseCompanyDTO(BaseModel):
    """Allowlisted corporate profile DTO from UK Companies House."""

    model_config = ConfigDict(extra="ignore")

    company_number: str
    company_name: str
    company_status: str
    type: str | None = None
    date_of_creation: date | None = None
    sic_codes: list[str] = Field(default_factory=list)
    registered_office_address: CompaniesHouseAddressDTO | None = None

    @field_validator("company_number")
    @classmethod
    def _validate_company_number(cls, value: str) -> str:
        return normalize_company_number(value)

    @field_validator("company_name", "company_status")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Required text field must not be empty")
        return cleaned

    @field_validator("type")
    @classmethod
    def _clean_type(cls, value: str | None) -> str | None:
        return _strip_optional_text(value)

    @field_validator("sic_codes", mode="before")
    @classmethod
    def _normalize_sic_codes(cls, value: object) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("sic_codes must be a list")
        return [str(item).strip() for item in value if str(item).strip()]


@dataclass(slots=True)
class CompanyRecord:
    """Normalized company row ready for persistence in registry_sync.companies."""

    source: SourceName
    external_id: str
    legal_name: str
    normalized_name: str
    jurisdiction: Jurisdiction
    status: str
    company_type: str | None
    sic_codes: list[str] | None
    incorporation_date: date | None
    registered_country: str | None
    registered_locality: str | None
    source_url: str
    raw_hash: str
    source_updated_at: datetime | None


@dataclass(slots=True)
class CompanyFactRecord:
    """Normalized XBRL fact row ready for persistence in registry_sync.company_facts."""

    taxonomy: str
    concept: str
    unit: str
    val: Decimal
    accn: str
    form: str
    filed_date: date
    period_start: date | None
    period_end: date
    fiscal_year: int | None
    fiscal_period: str | None
    source_url: str


@dataclass(slots=True)
class EntityWatermark:
    """Per-entity incremental sync watermark from registry_sync.watermarks."""

    source: SourceName
    entity_key: str
    last_filed_date: date | None
    last_etag: str | None
    last_payload_hash: str | None


@dataclass(slots=True)
class FetchResult:
    """Outcome of fetching and parsing one entity from an external registry source."""

    status: Literal["fetched", "unchanged"]
    company: CompanyRecord | None
    facts: list[CompanyFactRecord]
    etag: str | None
    payload_hash: str | None
    last_filed_date: date | None
    requests_made: int
    rate_limit_429_count: int


@dataclass(frozen=True, slots=True)
class SyncTarget:
    """Single corporate identifier targeted for synchronization."""

    source: SourceName
    external_id: str


@dataclass(slots=True)
class SyncSummary:
    """Final metrics and outcome for a registry-sync run."""

    run_id: UUID
    source: str
    status: SyncStatusValue
    entities_requested: int
    entities_succeeded: int
    entities_skipped_unchanged: int
    entities_failed: int
    facts_upserted: int
    requests_made: int
    rate_limit_429_count: int
    duration_ms: int
    error_summary: str | None
