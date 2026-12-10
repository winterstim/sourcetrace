import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from weakref import WeakKeyDictionary

import httpx

from registry_sync.config import RegistrySyncSettings
from registry_sync.models import (
    EntityWatermark,
    FetchResult,
    ResponseSizeExceededError,
    SourceName,
    validate_source_url,
)
from sourcetrace_platform.http import RateLimitedClient


@dataclass(slots=True)
class HttpTelemetry:
    """Mutable per-client HTTP wire request and 429 counter."""

    requests_made: int = 0
    rate_limit_429_count: int = 0


@dataclass(slots=True)
class ConditionalFetchOutcome:
    """Result of a conditional HTTP GET with 304, SHA-256 skip, and byte cap enforcement."""

    not_modified: bool
    raw_bytes: bytes | None
    payload_hash: str | None
    etag: str | None
    requests_made: int
    rate_limit_429_count: int


@dataclass(frozen=True, slots=True)
class SourceHandler:
    """Plain-function interface for a corporate registry data source."""

    name: SourceName
    validate_credentials: Callable[[RegistrySyncSettings], None]
    build_client: Callable[[RegistrySyncSettings], RateLimitedClient]
    fetch_entity: Callable[
        [
            RateLimitedClient,
            str,
            EntityWatermark | None,
            frozenset[str],
            date | None,
            int,
        ],
        FetchResult,
    ]
    abort_remaining_on_429: bool = False


_CLIENT_TELEMETRY: WeakKeyDictionary[RateLimitedClient, HttpTelemetry] = WeakKeyDictionary()


def attach_client_telemetry(client: RateLimitedClient) -> HttpTelemetry:
    """Attach a wire-level response hook to a RateLimitedClient when supported."""
    telemetry = _CLIENT_TELEMETRY.get(client)
    if telemetry is not None:
        return telemetry
    telemetry = HttpTelemetry()
    _CLIENT_TELEMETRY[client] = telemetry
    inner = getattr(client, "_client", None)
    event_hooks = getattr(inner, "event_hooks", None)
    if isinstance(event_hooks, dict):
        response_hooks = event_hooks.setdefault("response", [])
        if isinstance(response_hooks, list):

            def _on_response(response: httpx.Response) -> None:
                telemetry.requests_made += 1
                if response.status_code == 429:
                    telemetry.rate_limit_429_count += 1

            response_hooks.append(_on_response)
    return telemetry


def get_client_telemetry(client: RateLimitedClient) -> HttpTelemetry:
    """Return attached telemetry for a RateLimitedClient, attaching if needed."""
    return attach_client_telemetry(client)


def fetch_conditional_json(
    client: RateLimitedClient,
    *,
    url: str,
    allowed_hosts: frozenset[str],
    watermark: EntityWatermark | None,
    since: date | None,
    max_response_bytes: int,
) -> ConditionalFetchOutcome:
    """Fetch JSON over HTTPS with If-None-Match, 304/SHA-256 skip, and size limits."""
    validated_url = validate_source_url(url, allowed_hosts)
    req_headers: dict[str, str] | None = None
    if watermark is not None and watermark.last_etag:
        req_headers = {"If-None-Match": watermark.last_etag}

    telemetry = attach_client_telemetry(client)
    before_reqs = telemetry.requests_made
    before_429 = telemetry.rate_limit_429_count

    try:
        response = client.get(validated_url, headers=req_headers)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 304:
            reqs_delta = max(1, telemetry.requests_made - before_reqs)
            rl_delta = telemetry.rate_limit_429_count - before_429
            etag = exc.response.headers.get("ETag") or (
                watermark.last_etag if watermark is not None else None
            )
            return ConditionalFetchOutcome(
                not_modified=True,
                raw_bytes=None,
                payload_hash=watermark.last_payload_hash if watermark is not None else None,
                etag=etag,
                requests_made=reqs_delta,
                rate_limit_429_count=rl_delta,
            )
        if telemetry.requests_made == before_reqs:
            telemetry.requests_made += 1
            if exc.response.status_code == 429:
                telemetry.rate_limit_429_count += 1
        raise
    except httpx.HTTPError:
        if telemetry.requests_made == before_reqs:
            telemetry.requests_made += 1
        raise

    reqs_delta = max(1, telemetry.requests_made - before_reqs)
    rl_delta = telemetry.rate_limit_429_count - before_429

    content_length = response.headers.get("Content-Length")
    if content_length is not None:
        try:
            declared_size = int(content_length)
        except ValueError:
            declared_size = -1
        if declared_size > max_response_bytes:
            raise ResponseSizeExceededError(
                f"Response Content-Length {declared_size} exceeds cap {max_response_bytes}"
            )

    raw_bytes = response.content
    if len(raw_bytes) > max_response_bytes:
        raise ResponseSizeExceededError(
            f"Response body size {len(raw_bytes)} exceeds cap {max_response_bytes}"
        )

    payload_hash = hashlib.sha256(raw_bytes).hexdigest()
    etag = response.headers.get("ETag")

    if since is None and watermark is not None and watermark.last_payload_hash == payload_hash:
        return ConditionalFetchOutcome(
            not_modified=True,
            raw_bytes=None,
            payload_hash=payload_hash,
            etag=etag or watermark.last_etag,
            requests_made=reqs_delta,
            rate_limit_429_count=rl_delta,
        )

    return ConditionalFetchOutcome(
        not_modified=False,
        raw_bytes=raw_bytes,
        payload_hash=payload_hash,
        etag=etag,
        requests_made=reqs_delta,
        rate_limit_429_count=rl_delta,
    )


def _build_registry() -> dict[SourceName, SourceHandler]:
    from registry_sync.sources.companies_house import (
        build_companies_house_client,
        fetch_companies_house_entity,
        validate_companies_house_credentials,
    )
    from registry_sync.sources.edgar import (
        build_edgar_client,
        fetch_edgar_entity,
        validate_edgar_credentials,
    )

    return {
        "sec_edgar": SourceHandler(
            name="sec_edgar",
            validate_credentials=validate_edgar_credentials,
            build_client=build_edgar_client,
            fetch_entity=fetch_edgar_entity,
        ),
        "companies_house": SourceHandler(
            name="companies_house",
            validate_credentials=validate_companies_house_credentials,
            build_client=build_companies_house_client,
            fetch_entity=fetch_companies_house_entity,
            abort_remaining_on_429=True,
        ),
    }


SOURCE_REGISTRY: dict[SourceName, SourceHandler] = _build_registry()


def get_source_handler(source: SourceName) -> SourceHandler:
    """Return the registered SourceHandler for a corporate registry source."""
    return SOURCE_REGISTRY[source]
