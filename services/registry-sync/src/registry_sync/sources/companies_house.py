from datetime import date

from pydantic import ValidationError

from registry_sync.config import RegistrySyncSettings
from registry_sync.models import (
    CompaniesHouseCompanyDTO,
    CompanyRecord,
    EntityWatermark,
    FetchResult,
    MissingCredentialError,
    PayloadValidationError,
    normalize_company_name,
    normalize_company_number,
)
from registry_sync.sources import attach_client_telemetry, fetch_conditional_json
from sourcetrace_platform.http import RateLimitedClient

COMPANIES_HOUSE_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {"api.company-information.service.gov.uk"}
)
_CH_MAX_RPS = 10.0


def _resolve_ch_api_key(settings: RegistrySyncSettings) -> str:
    api_key = settings.companies_house_api_key.get_secret_value().strip()
    if not api_key:
        raise MissingCredentialError("COMPANIES_HOUSE_API_KEY")
    return api_key


def validate_companies_house_credentials(settings: RegistrySyncSettings) -> None:
    """Fail fast if COMPANIES_HOUSE_API_KEY is missing."""
    _resolve_ch_api_key(settings)


def build_companies_house_client(settings: RegistrySyncSettings) -> RateLimitedClient:
    """Construct a rate-limited HTTP client configured for UK Companies House."""
    api_key = _resolve_ch_api_key(settings)
    client = RateLimitedClient(
        max_rps=_CH_MAX_RPS,
        max_per_5min=settings.ch_max_per_5min,
        headers={"Accept": "application/json"},
        auth=(api_key, ""),
    )
    attach_client_telemetry(client)
    return client


def build_companies_house_url(company_number: str) -> str:
    """Build the canonical Companies House company profile URL."""
    normalized = normalize_company_number(company_number)
    return f"https://api.company-information.service.gov.uk/company/{normalized}"


def parse_companies_house_company(
    raw_bytes: bytes,
    *,
    expected_company_number: str,
    source_url: str,
    payload_hash: str,
) -> CompanyRecord:
    """Parse a Companies House profile JSON payload through strict no-PII DTOs."""
    try:
        dto = CompaniesHouseCompanyDTO.model_validate_json(raw_bytes)
    except (ValidationError, ValueError) as exc:
        raise PayloadValidationError(
            f"Invalid Companies House payload for {expected_company_number}: {exc}"
        ) from exc

    if dto.company_number != expected_company_number:
        raise PayloadValidationError(
            f"Companies House number mismatch: expected {expected_company_number}, "
            f"got {dto.company_number}"
        )

    addr = dto.registered_office_address
    return CompanyRecord(
        source="companies_house",
        external_id=dto.company_number,
        legal_name=dto.company_name,
        normalized_name=normalize_company_name(dto.company_name),
        jurisdiction="UK",
        status=dto.company_status,
        company_type=dto.type,
        sic_codes=dto.sic_codes or None,
        incorporation_date=dto.date_of_creation,
        registered_country=addr.country if addr is not None else None,
        registered_locality=addr.locality if addr is not None else None,
        source_url=source_url,
        raw_hash=payload_hash,
        source_updated_at=None,
    )


def fetch_companies_house_entity(
    client: RateLimitedClient,
    external_id: str,
    watermark: EntityWatermark | None,
    allowlisted_concepts: frozenset[str],
    since: date | None,
    max_response_bytes: int,
) -> FetchResult:
    """Fetch and parse one Companies House company profile with conditional GET."""
    del allowlisted_concepts
    company_number = normalize_company_number(external_id)
    url = build_companies_house_url(company_number)
    outcome = fetch_conditional_json(
        client,
        url=url,
        allowed_hosts=COMPANIES_HOUSE_ALLOWED_HOSTS,
        watermark=watermark,
        since=since,
        max_response_bytes=max_response_bytes,
    )
    if outcome.not_modified:
        return FetchResult(
            status="unchanged",
            company=None,
            facts=[],
            etag=outcome.etag,
            payload_hash=outcome.payload_hash,
            last_filed_date=watermark.last_filed_date if watermark is not None else None,
            requests_made=outcome.requests_made,
            rate_limit_429_count=outcome.rate_limit_429_count,
        )

    assert outcome.raw_bytes is not None and outcome.payload_hash is not None
    company = parse_companies_house_company(
        outcome.raw_bytes,
        expected_company_number=company_number,
        source_url=url,
        payload_hash=outcome.payload_hash,
    )
    return FetchResult(
        status="fetched",
        company=company,
        facts=[],
        etag=outcome.etag,
        payload_hash=outcome.payload_hash,
        last_filed_date=None,
        requests_made=outcome.requests_made,
        rate_limit_429_count=outcome.rate_limit_429_count,
    )
