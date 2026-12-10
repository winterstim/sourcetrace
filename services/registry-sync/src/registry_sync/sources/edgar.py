import json
from datetime import date

from pydantic import ValidationError

from registry_sync.config import RegistrySyncSettings
from registry_sync.models import (
    CompanyFactRecord,
    CompanyRecord,
    EdgarCompanyFactsEnvelope,
    EdgarConceptPayload,
    EntityWatermark,
    FetchResult,
    MissingCredentialError,
    PayloadValidationError,
    RegistrySyncError,
    normalize_cik,
    normalize_company_name,
)
from registry_sync.sources import attach_client_telemetry, fetch_conditional_json
from sourcetrace_platform.http import RateLimitedClient

EDGAR_ALLOWED_HOSTS: frozenset[str] = frozenset({"data.sec.gov"})


def _resolve_sec_user_agent(settings: RegistrySyncSettings) -> str:
    user_agent = settings.sec_user_agent.get_secret_value().strip()
    if not user_agent:
        raise MissingCredentialError("SEC_USER_AGENT")
    if "\r" in user_agent or "\n" in user_agent:
        raise RegistrySyncError("SEC_USER_AGENT must not contain newline characters")
    return user_agent


def validate_edgar_credentials(settings: RegistrySyncSettings) -> None:
    """Fail fast if SEC_USER_AGENT is missing or malformed."""
    _resolve_sec_user_agent(settings)


def build_edgar_client(settings: RegistrySyncSettings) -> RateLimitedClient:
    """Construct a rate-limited HTTP client configured for SEC EDGAR companyfacts."""
    user_agent = _resolve_sec_user_agent(settings)
    client = RateLimitedClient(
        max_rps=settings.sec_max_rps,
        max_per_5min=None,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/json",
        },
    )
    attach_client_telemetry(client)
    return client


def build_edgar_companyfacts_url(cik: str) -> str:
    """Build the canonical SEC EDGAR companyfacts URL for a 10-digit CIK."""
    cik10 = normalize_cik(cik)
    return f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"


def parse_edgar_company_facts(
    raw_bytes: bytes,
    *,
    expected_cik10: str,
    source_url: str,
    payload_hash: str,
    allowlisted_concepts: frozenset[str],
    since: date | None = None,
) -> tuple[CompanyRecord, list[CompanyFactRecord], date | None]:
    """Parse SEC EDGAR companyfacts JSON through strict allowlist-only DTOs."""
    try:
        decoded = json.loads(raw_bytes.decode("utf-8"))
        envelope = EdgarCompanyFactsEnvelope.model_validate(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        raise PayloadValidationError(
            f"Invalid SEC EDGAR payload for {expected_cik10}: {exc}"
        ) from exc

    if envelope.cik != expected_cik10:
        raise PayloadValidationError(
            f"SEC EDGAR CIK mismatch: expected {expected_cik10}, got {envelope.cik}"
        )

    company = CompanyRecord(
        source="sec_edgar",
        external_id=expected_cik10,
        legal_name=envelope.entity_name,
        normalized_name=normalize_company_name(envelope.entity_name),
        jurisdiction="US",
        status="active",
        company_type=None,
        sic_codes=None,
        incorporation_date=None,
        registered_country=None,
        registered_locality=None,
        source_url=source_url,
        raw_hash=payload_hash,
        source_updated_at=None,
    )

    deduped: dict[tuple[str, str, str, str, date | None, date, str], CompanyFactRecord] = {}
    max_filed_date: date | None = None

    for taxonomy_raw, concepts_map in envelope.facts.items():
        taxonomy = taxonomy_raw.strip()
        if not taxonomy:
            continue
        for concept_raw, raw_concept_payload in concepts_map.items():
            concept = concept_raw.strip()
            if concept not in allowlisted_concepts:
                continue
            try:
                concept_dto = EdgarConceptPayload.model_validate(raw_concept_payload)
            except (ValidationError, ValueError) as exc:
                raise PayloadValidationError(
                    f"Invalid SEC EDGAR concept {taxonomy}.{concept} for {expected_cik10}: {exc}"
                ) from exc

            for unit_raw, items in concept_dto.units.items():
                unit = unit_raw.strip()
                if not unit:
                    continue
                for item in items:
                    if max_filed_date is None or item.filed > max_filed_date:
                        max_filed_date = item.filed
                    if since is not None and item.filed < since:
                        continue
                    fact = CompanyFactRecord(
                        taxonomy=taxonomy,
                        concept=concept,
                        unit=unit,
                        val=item.val,
                        accn=item.accn,
                        form=item.form,
                        filed_date=item.filed,
                        period_start=item.start,
                        period_end=item.end,
                        fiscal_year=item.fy,
                        fiscal_period=item.fp,
                        source_url=source_url,
                    )
                    key = (
                        fact.taxonomy,
                        fact.concept,
                        fact.unit,
                        fact.accn,
                        fact.period_start,
                        fact.period_end,
                        fact.form,
                    )
                    deduped[key] = fact

    return company, list(deduped.values()), max_filed_date


def fetch_edgar_entity(
    client: RateLimitedClient,
    external_id: str,
    watermark: EntityWatermark | None,
    allowlisted_concepts: frozenset[str],
    since: date | None,
    max_response_bytes: int,
) -> FetchResult:
    """Fetch and parse one SEC EDGAR entity with conditional GET and SHA-256 skip."""
    cik10 = normalize_cik(external_id)
    url = build_edgar_companyfacts_url(cik10)
    outcome = fetch_conditional_json(
        client,
        url=url,
        allowed_hosts=EDGAR_ALLOWED_HOSTS,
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
    company, facts, max_filed_date = parse_edgar_company_facts(
        outcome.raw_bytes,
        expected_cik10=cik10,
        source_url=url,
        payload_hash=outcome.payload_hash,
        allowlisted_concepts=allowlisted_concepts,
        since=since,
    )
    return FetchResult(
        status="fetched",
        company=company,
        facts=facts,
        etag=outcome.etag,
        payload_hash=outcome.payload_hash,
        last_filed_date=max_filed_date,
        requests_made=outcome.requests_made,
        rate_limit_429_count=outcome.rate_limit_429_count,
    )
