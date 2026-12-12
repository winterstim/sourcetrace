import asyncio
import hashlib
import json
import time
from collections.abc import Callable
from typing import Any

import httpx
import structlog
from pydantic import BaseModel, ValidationError
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    Retrying,
    retry_if_exception,
)

from llm_adapter.breaker import check_breaker, record_failure, record_success
from llm_adapter.call_log import CallLogRecord, CallLogStatus, write_call_log
from llm_adapter.config import LLMAdapterSettings, resolve_api_key
from llm_adapter.drivers import (
    RawProviderResult,
    dispatch_async,
    dispatch_sync,
    resolve_log_model,
    scrub_text,
)
from llm_adapter.models import (
    AdapterError,
    LLMRequest,
    LLMResponse,
    ProviderHTTPError,
    ProviderRefusalError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
    SchemaValidationError,
    TokenUsage,
    TruncatedOutputError,
)
from llm_adapter.pacing import (
    allowed_retries,
    compute_wait,
    get_clock,
    limiter_for,
    plan_wait,
)
from llm_adapter.pricing import estimate_cost
from llm_adapter.structured import (
    build_repair_request,
    parse_tolerant,
    resolve_structured_mode,
    with_json_instruction,
)

_HANDLED_DISPATCH_ERRORS = (
    RateLimitError,
    ProviderTimeoutError,
    ProviderHTTPError,
    ProviderRefusalError,
    ProviderUnavailableError,
    TruncatedOutputError,
)
_REPAIR_ATTEMPT_BASE = 1000
_REPAIR_ATTEMPT_STRIDE = 100
_REPAIR_MAX_TRIES = 3

_logger = structlog.get_logger("llm_adapter.client")


def compute_prompt_sha256(request: LLMRequest[Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of the request prompt and schema name."""
    payload = {
        "schema": request.response_schema.__name__,
        "messages": [
            {
                "role": msg.role,
                "content": msg.content,
                "attachments": [
                    {
                        "mime_type": att.mime_type,
                        "sha256": hashlib.sha256(att.data_b64.encode("ascii")).hexdigest(),
                    }
                    for att in msg.attachments
                ],
            }
            for msg in request.messages
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, AdapterError) and exc.retryable


def _last_exception(retry_state: RetryCallState) -> BaseException | None:
    outcome = retry_state.outcome
    if outcome is not None and outcome.failed:
        return outcome.exception()
    return None


def _make_wait(settings: LLMAdapterSettings) -> Callable[[RetryCallState], float]:
    def wait(retry_state: RetryCallState) -> float:
        value = compute_wait(
            _last_exception(retry_state),
            retry_state.attempt_number,
            base_s=settings.retry_backoff_base_s,
            cap_s=settings.retry_backoff_cap_s,
        )
        remaining = settings.retry_max_total_wait_s - retry_state.idle_for
        return max(0.0, min(value, remaining))

    return wait


def _make_stop(settings: LLMAdapterSettings, max_retries: int) -> Callable[[RetryCallState], bool]:
    """Stop when the retry count or the bounded total wait is used up."""

    def stop(retry_state: RetryCallState) -> bool:
        exc = _last_exception(retry_state)
        budget = allowed_retries(exc, max_retries, settings.rate_limit_max_retries)
        if retry_state.attempt_number > budget:
            return True
        needed = plan_wait(
            exc,
            retry_state.attempt_number,
            base_s=settings.retry_backoff_base_s,
            cap_s=settings.retry_backoff_cap_s,
        )
        return retry_state.idle_for + needed > settings.retry_max_total_wait_s

    return stop


def _acquire_slot_sync(request: LLMRequest[Any], settings: LLMAdapterSettings) -> None:
    limiter = limiter_for(request.provider, request.model, settings.requests_per_minute)
    if limiter is not None:
        limiter.acquire()


async def _acquire_slot_async(request: LLMRequest[Any], settings: LLMAdapterSettings) -> None:
    limiter = limiter_for(request.provider, request.model, settings.requests_per_minute)
    if limiter is not None:
        await limiter.aacquire()


def _error_status(exc: AdapterError) -> CallLogStatus:
    if isinstance(exc, RateLimitError):
        return "rate_limited"
    if isinstance(exc, ProviderRefusalError):
        return "refused"
    if isinstance(exc, SchemaValidationError):
        return "schema_error"
    return "error"


def _build_failure_record(
    request: LLMRequest[Any],
    exc: AdapterError,
    *,
    settings: LLMAdapterSettings,
    prompt_sha256: str,
    attempt_num: int,
    attempt_latency_ms: int,
) -> CallLogRecord:
    status = _error_status(exc)
    model_for_log = resolve_log_model(request, settings)
    _logger.warning(
        "llm_call_attempt_failed",
        run_id=str(request.run_id),
        caller_service=request.caller_service,
        provider=request.provider,
        model=model_for_log,
        attempt=attempt_num,
        status=status,
        error_type=type(exc).__name__,
        latency_ms=attempt_latency_ms,
        prompt_sha256=prompt_sha256,
    )
    return CallLogRecord(
        run_id=request.run_id,
        caller_service=request.caller_service,
        idempotency_key=request.idempotency_key,
        attempt=attempt_num,
        provider=request.provider,
        model=model_for_log,
        prompt_sha256=prompt_sha256,
        schema_name=request.response_schema.__name__,
        status=status,
        input_tokens=exc.input_tokens,
        output_tokens=exc.output_tokens,
        estimated_cost_usd=None,
        latency_ms=attempt_latency_ms,
        error_type=type(exc).__name__,
    )


def _build_usage(request: LLMRequest[Any], raw: RawProviderResult) -> TokenUsage:
    cost_usd, pricing_version = estimate_cost(
        request.provider,
        raw.model,
        raw.input_tokens,
        raw.output_tokens,
        cached_input_tokens=raw.cached_input_tokens,
    )
    return TokenUsage(
        input_tokens=raw.input_tokens,
        output_tokens=raw.output_tokens,
        cached_input_tokens=raw.cached_input_tokens,
        total_tokens=raw.total_tokens,
        estimated_cost_usd=cost_usd,
        pricing_version=pricing_version,
    )


def _format_validation_detail(exc: ValidationError, settings: LLMAdapterSettings) -> str:
    parts = [
        f"{'.'.join(str(segment) for segment in err['loc']) or '<root>'}: {err['msg']}"
        for err in exc.errors(include_input=False)
    ]
    return scrub_text("; ".join(parts) or "Validation failed", settings)


def _is_tolerant(
    request: LLMRequest[Any],
    raw: RawProviderResult,
    settings: LLMAdapterSettings,
) -> bool:
    """Prompted-JSON replies (by capability or after a native fallback) need tolerant parsing."""
    return raw.json_fallback or (
        resolve_structured_mode(request.provider, raw.model, settings) == "json_prompt"
    )


def _prepare_request[T: BaseModel](
    request: LLMRequest[T],
    settings: LLMAdapterSettings,
) -> LLMRequest[T]:
    """Add the JSON schema instruction when the provider/model is driven by prompted JSON."""
    if resolve_structured_mode(
        request.provider, resolve_log_model(request, settings), settings
    ) == ("json_prompt"):
        return with_json_instruction(request)
    return request


def _validate_parsed[T: BaseModel](
    request: LLMRequest[T],
    raw: RawProviderResult,
    settings: LLMAdapterSettings,
    *,
    tolerant: bool = False,
) -> tuple[T | None, SchemaValidationError | None]:
    detail: str
    if tolerant:
        parsed, error, note = parse_tolerant(request.response_schema, raw.raw_text)
        if parsed is not None:
            return parsed, None
        detail = (
            _format_validation_detail(error, settings)
            if error is not None
            else scrub_text(note or "Validation failed", settings)
        )
    else:
        try:
            return request.response_schema.model_validate_json(raw.raw_text), None
        except ValidationError as exc:
            detail = _format_validation_detail(exc, settings)
    schema_err = SchemaValidationError(
        detail,
        raw_text=raw.raw_text,
        provider_request_id=raw.provider_request_id,
        input_tokens=raw.input_tokens,
        output_tokens=raw.output_tokens,
    )
    return None, schema_err


def _build_schema_error_record(
    request: LLMRequest[Any],
    raw: RawProviderResult,
    usage: TokenUsage,
    *,
    prompt_sha256: str,
    attempt_num: int,
    attempt_latency_ms: int,
) -> CallLogRecord:
    _logger.warning(
        "llm_call_schema_error",
        run_id=str(request.run_id),
        caller_service=request.caller_service,
        provider=request.provider,
        model=raw.model,
        attempt=attempt_num,
        latency_ms=attempt_latency_ms,
        prompt_sha256=prompt_sha256,
    )
    return CallLogRecord(
        run_id=request.run_id,
        caller_service=request.caller_service,
        idempotency_key=request.idempotency_key,
        attempt=attempt_num,
        provider=request.provider,
        model=raw.model,
        prompt_sha256=prompt_sha256,
        schema_name=request.response_schema.__name__,
        status="schema_error",
        input_tokens=raw.input_tokens,
        output_tokens=raw.output_tokens,
        estimated_cost_usd=usage.estimated_cost_usd,
        latency_ms=attempt_latency_ms,
        error_type="SchemaValidationError",
    )


def _emit_success[T: BaseModel](
    request: LLMRequest[T],
    raw: RawProviderResult,
    parsed: T,
    usage: TokenUsage,
    *,
    prompt_sha256: str,
    attempt_num: int,
    attempt_latency_ms: int,
    total_latency_ms: int,
) -> tuple[LLMResponse[T], CallLogRecord]:
    response = LLMResponse[T](
        parsed=parsed,
        raw_text=raw.raw_text,
        provider=request.provider,
        model=raw.model,
        provider_request_id=raw.provider_request_id,
        usage=usage,
        latency_ms=total_latency_ms,
        attempts=attempt_num,
        prompt_sha256=prompt_sha256,
    )
    _logger.info(
        "llm_call_succeeded",
        run_id=str(request.run_id),
        caller_service=request.caller_service,
        provider=request.provider,
        model=raw.model,
        attempt=attempt_num,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        estimated_cost_usd=str(usage.estimated_cost_usd),
        latency_ms=total_latency_ms,
        prompt_sha256=prompt_sha256,
    )
    record = CallLogRecord(
        run_id=request.run_id,
        caller_service=request.caller_service,
        idempotency_key=request.idempotency_key,
        attempt=attempt_num,
        provider=request.provider,
        model=raw.model,
        prompt_sha256=prompt_sha256,
        schema_name=request.response_schema.__name__,
        status="ok",
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        estimated_cost_usd=usage.estimated_cost_usd,
        latency_ms=attempt_latency_ms,
        error_type=None,
    )
    return response, record


def _process_raw_result[T: BaseModel](
    request: LLMRequest[T],
    raw: RawProviderResult,
    settings: LLMAdapterSettings,
    *,
    prompt_sha256: str,
    attempt_num: int,
    attempt_start: float,
    total_start: float,
    tolerant: bool = False,
) -> tuple[LLMResponse[T] | None, CallLogRecord, SchemaValidationError | None]:
    attempt_latency = max(0, round((time.monotonic() - attempt_start) * 1000))
    total_latency = max(0, round((time.monotonic() - total_start) * 1000))
    usage = _build_usage(request, raw)
    parsed, schema_err = _validate_parsed(request, raw, settings, tolerant=tolerant)
    if schema_err is not None:
        record = _build_schema_error_record(
            request,
            raw,
            usage,
            prompt_sha256=prompt_sha256,
            attempt_num=attempt_num,
            attempt_latency_ms=attempt_latency,
        )
        return None, record, schema_err
    assert parsed is not None
    response, record = _emit_success(
        request,
        raw,
        parsed,
        usage,
        prompt_sha256=prompt_sha256,
        attempt_num=attempt_num,
        attempt_latency_ms=attempt_latency,
        total_latency_ms=total_latency,
    )
    return response, record, None


def _repair_attempt_number(attempt_num: int, repair_try: int = 0) -> int:
    """Number a repair call in its own range (1000+) so call-log keys never collide with
    the numbered retry attempts of the first call."""
    return _REPAIR_ATTEMPT_BASE + _REPAIR_ATTEMPT_STRIDE * repair_try + attempt_num


def _merge_usage(first: TokenUsage, second: TokenUsage) -> TokenUsage:
    return TokenUsage(
        input_tokens=first.input_tokens + second.input_tokens,
        output_tokens=first.output_tokens + second.output_tokens,
        cached_input_tokens=first.cached_input_tokens + second.cached_input_tokens,
        total_tokens=first.total_tokens + second.total_tokens,
        estimated_cost_usd=first.estimated_cost_usd + second.estimated_cost_usd,
        pricing_version=first.pricing_version,
    )


def _finish_repair[T: BaseModel](
    request: LLMRequest[T],
    first_raw: RawProviderResult,
    first_usage: TokenUsage,
    response: LLMResponse[T] | None,
    schema_err: SchemaValidationError | None,
    *,
    attempt_num: int,
) -> LLMResponse[T]:
    if response is not None:
        return response.model_copy(
            update={
                "usage": _merge_usage(first_usage, response.usage),
                "attempts": attempt_num + 1,
            }
        )
    assert schema_err is not None
    raise SchemaValidationError(
        schema_err.validation_detail,
        raw_text=schema_err.raw_text,
        provider_request_id=schema_err.provider_request_id,
        input_tokens=first_raw.input_tokens + (schema_err.input_tokens or 0),
        output_tokens=first_raw.output_tokens + (schema_err.output_tokens or 0),
    )


def _repair_enabled(settings: LLMAdapterSettings) -> bool:
    return settings.json_repair_retry


def _repair_failed(
    schema_err: SchemaValidationError,
    first_raw: RawProviderResult,
) -> SchemaValidationError:
    """The original schema error (with the first call's tokens) when repair cannot help."""
    return SchemaValidationError(
        schema_err.validation_detail,
        raw_text=schema_err.raw_text,
        provider_request_id=schema_err.provider_request_id,
        input_tokens=first_raw.input_tokens + (schema_err.input_tokens or 0),
        output_tokens=first_raw.output_tokens + (schema_err.output_tokens or 0),
    )


def _repair_wait(exc: AdapterError, try_number: int, settings: LLMAdapterSettings) -> float | None:
    """Seconds to wait before another repair try, or None when repair should give up."""
    if not exc.retryable or try_number >= _REPAIR_MAX_TRIES:
        return None
    wait = compute_wait(
        exc,
        try_number,
        base_s=settings.retry_backoff_base_s,
        cap_s=settings.retry_backoff_cap_s,
    )
    if wait > settings.retry_max_total_wait_s:
        return None
    return wait


def _repair_sync[T: BaseModel](
    request: LLMRequest[T],
    send_request: LLMRequest[T],
    first_raw: RawProviderResult,
    schema_err: SchemaValidationError,
    api_key: str,
    settings: LLMAdapterSettings,
    http_client: httpx.Client | None,
    *,
    prompt_sha256: str,
    attempt_num: int,
    total_start: float,
) -> LLMResponse[T]:
    """Make a repair call that shows the model its validation error; fail closed after it.

    The repair has its own small retry loop so a rate limit here never replays the first call.
    """
    repair_request = build_repair_request(
        send_request, first_raw.raw_text, schema_err.validation_detail
    )
    for try_number in range(1, _REPAIR_MAX_TRIES + 1):
        repair_num = _repair_attempt_number(attempt_num, try_number - 1)
        start = time.monotonic()
        try:
            _acquire_slot_sync(request, settings)
            raw = dispatch_sync(repair_request, api_key, settings, http_client)
        except _HANDLED_DISPATCH_ERRORS as exc:
            latency = max(0, round((time.monotonic() - start) * 1000))
            write_call_log(
                _build_failure_record(
                    request,
                    exc,
                    settings=settings,
                    prompt_sha256=prompt_sha256,
                    attempt_num=repair_num,
                    attempt_latency_ms=latency,
                ),
                settings,
            )
            wait = _repair_wait(exc, try_number, settings)
            if wait is None:
                raise _repair_failed(schema_err, first_raw) from None
            get_clock().sleep(wait)
            continue
        response, record, err = _process_raw_result(
            request,
            raw,
            settings,
            prompt_sha256=prompt_sha256,
            attempt_num=repair_num,
            attempt_start=start,
            total_start=total_start,
            tolerant=True,
        )
        write_call_log(record, settings)
        return _finish_repair(
            request,
            first_raw,
            _build_usage(request, first_raw),
            response,
            err,
            attempt_num=attempt_num,
        )
    raise _repair_failed(schema_err, first_raw)


async def _repair_async[T: BaseModel](
    request: LLMRequest[T],
    send_request: LLMRequest[T],
    first_raw: RawProviderResult,
    schema_err: SchemaValidationError,
    api_key: str,
    settings: LLMAdapterSettings,
    http_client: httpx.AsyncClient | None,
    *,
    prompt_sha256: str,
    attempt_num: int,
    total_start: float,
) -> LLMResponse[T]:
    """Async twin of _repair_sync."""
    repair_request = build_repair_request(
        send_request, first_raw.raw_text, schema_err.validation_detail
    )
    for try_number in range(1, _REPAIR_MAX_TRIES + 1):
        repair_num = _repair_attempt_number(attempt_num, try_number - 1)
        start = time.monotonic()
        try:
            await _acquire_slot_async(request, settings)
            raw = await dispatch_async(repair_request, api_key, settings, http_client)
        except _HANDLED_DISPATCH_ERRORS as exc:
            latency = max(0, round((time.monotonic() - start) * 1000))
            await asyncio.to_thread(
                write_call_log,
                _build_failure_record(
                    request,
                    exc,
                    settings=settings,
                    prompt_sha256=prompt_sha256,
                    attempt_num=repair_num,
                    attempt_latency_ms=latency,
                ),
                settings,
            )
            wait = _repair_wait(exc, try_number, settings)
            if wait is None:
                raise _repair_failed(schema_err, first_raw) from None
            await get_clock().asleep(wait)
            continue
        response, record, err = _process_raw_result(
            request,
            raw,
            settings,
            prompt_sha256=prompt_sha256,
            attempt_num=repair_num,
            attempt_start=start,
            total_start=total_start,
            tolerant=True,
        )
        await asyncio.to_thread(write_call_log, record, settings)
        return _finish_repair(
            request,
            first_raw,
            _build_usage(request, first_raw),
            response,
            err,
            attempt_num=attempt_num,
        )
    raise _repair_failed(schema_err, first_raw)


def _breaker_model(request: LLMRequest[Any], settings: LLMAdapterSettings) -> str:
    return resolve_log_model(request, settings)


def _counts_toward_breaker(exc: AdapterError) -> bool:
    if isinstance(exc, ProviderUnavailableError | RateLimitError):
        return True
    if isinstance(exc, ProviderHTTPError):
        return exc.retryable and (exc.status_code == 429 or exc.status_code >= 500)
    return False


def _note_breaker_failure(
    request: LLMRequest[Any], exc: AdapterError, settings: LLMAdapterSettings
) -> None:
    """Count an exhausted 429/5xx failure; a daily-quota error opens the breaker at once.

    Timeouts are not counted: one heavy document can time out repeatedly while the provider is
    healthy, and that must not stop the rest of the run.
    """
    if not _counts_toward_breaker(exc):
        return
    opened = record_failure(
        request.provider,
        _breaker_model(request, settings),
        threshold=settings.breaker_failure_threshold,
        cooldown_s=settings.breaker_cooldown_s,
        reason=type(exc).__name__,
        force_open=isinstance(exc, ProviderUnavailableError),
    )
    if opened:
        _logger.error(
            "llm_circuit_breaker_opened",
            provider=request.provider,
            model=_breaker_model(request, settings),
            cooldown_s=settings.breaker_cooldown_s,
            error_type=type(exc).__name__,
        )


def call_structured[T: BaseModel](
    request: LLMRequest[T],
    *,
    settings: LLMAdapterSettings | None = None,
    http_client: httpx.Client | None = None,
) -> LLMResponse[T]:
    """Execute a synchronous structured-output LLM call with retries, pricing, and audit logging.

    A circuit breaker per (provider, model) fails fast with ProviderUnavailableError after
    repeated exhausted retryable failures.
    """
    resolved_settings = settings if settings is not None else LLMAdapterSettings()
    api_key = resolve_api_key(request.provider, resolved_settings)
    check_breaker(request.provider, _breaker_model(request, resolved_settings))
    try:
        response = _call_structured_inner(request, resolved_settings, api_key, http_client)
    except AdapterError as exc:
        _note_breaker_failure(request, exc, resolved_settings)
        raise
    record_success(request.provider, _breaker_model(request, resolved_settings))
    return response


async def acall_structured[T: BaseModel](
    request: LLMRequest[T],
    *,
    settings: LLMAdapterSettings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> LLMResponse[T]:
    """Async twin of call_structured, with the same circuit breaker."""
    resolved_settings = settings if settings is not None else LLMAdapterSettings()
    api_key = resolve_api_key(request.provider, resolved_settings)
    check_breaker(request.provider, _breaker_model(request, resolved_settings))
    try:
        response = await _acall_structured_inner(request, resolved_settings, api_key, http_client)
    except AdapterError as exc:
        _note_breaker_failure(request, exc, resolved_settings)
        raise
    record_success(request.provider, _breaker_model(request, resolved_settings))
    return response


def _call_structured_inner[T: BaseModel](
    request: LLMRequest[T],
    resolved_settings: LLMAdapterSettings,
    api_key: str,
    http_client: httpx.Client | None,
) -> LLMResponse[T]:
    prompt_sha256 = compute_prompt_sha256(request)
    send_request = _prepare_request(request, resolved_settings)
    total_start = time.monotonic()

    retrying = Retrying(
        stop=_make_stop(resolved_settings, request.max_retries),
        wait=_make_wait(resolved_settings),
        retry=retry_if_exception(_is_retryable),
        sleep=get_clock().sleep,
        reraise=True,
    )

    for attempt in retrying:
        with attempt:
            attempt_num = attempt.retry_state.attempt_number
            attempt_start = time.monotonic()
            try:
                _acquire_slot_sync(request, resolved_settings)
                raw = dispatch_sync(send_request, api_key, resolved_settings, http_client)
            except _HANDLED_DISPATCH_ERRORS as exc:
                attempt_latency = max(0, round((time.monotonic() - attempt_start) * 1000))
                record = _build_failure_record(
                    request,
                    exc,
                    settings=resolved_settings,
                    prompt_sha256=prompt_sha256,
                    attempt_num=attempt_num,
                    attempt_latency_ms=attempt_latency,
                )
                write_call_log(record, resolved_settings)
                raise

            tolerant = _is_tolerant(request, raw, resolved_settings)
            response, record, schema_err = _process_raw_result(
                request,
                raw,
                resolved_settings,
                prompt_sha256=prompt_sha256,
                attempt_num=attempt_num,
                attempt_start=attempt_start,
                total_start=total_start,
                tolerant=tolerant,
            )
            write_call_log(record, resolved_settings)
            if schema_err is not None:
                if tolerant and _repair_enabled(resolved_settings):
                    return _repair_sync(
                        request,
                        send_request,
                        raw,
                        schema_err,
                        api_key,
                        resolved_settings,
                        http_client,
                        prompt_sha256=prompt_sha256,
                        attempt_num=attempt_num,
                        total_start=total_start,
                    )
                raise schema_err
            assert response is not None
            return response

    raise AssertionError("Unreachable")


async def _acall_structured_inner[T: BaseModel](
    request: LLMRequest[T],
    resolved_settings: LLMAdapterSettings,
    api_key: str,
    http_client: httpx.AsyncClient | None,
) -> LLMResponse[T]:
    prompt_sha256 = compute_prompt_sha256(request)
    send_request = _prepare_request(request, resolved_settings)
    total_start = time.monotonic()

    retrying = AsyncRetrying(
        stop=_make_stop(resolved_settings, request.max_retries),
        wait=_make_wait(resolved_settings),
        retry=retry_if_exception(_is_retryable),
        sleep=get_clock().asleep,
        reraise=True,
    )

    async for attempt in retrying:
        with attempt:
            attempt_num = attempt.retry_state.attempt_number
            attempt_start = time.monotonic()
            try:
                await _acquire_slot_async(request, resolved_settings)
                raw = await dispatch_async(send_request, api_key, resolved_settings, http_client)
            except _HANDLED_DISPATCH_ERRORS as exc:
                attempt_latency = max(0, round((time.monotonic() - attempt_start) * 1000))
                record = _build_failure_record(
                    request,
                    exc,
                    settings=resolved_settings,
                    prompt_sha256=prompt_sha256,
                    attempt_num=attempt_num,
                    attempt_latency_ms=attempt_latency,
                )
                await asyncio.to_thread(write_call_log, record, resolved_settings)
                raise

            tolerant = _is_tolerant(request, raw, resolved_settings)
            response, record, schema_err = _process_raw_result(
                request,
                raw,
                resolved_settings,
                prompt_sha256=prompt_sha256,
                attempt_num=attempt_num,
                attempt_start=attempt_start,
                total_start=total_start,
                tolerant=tolerant,
            )
            await asyncio.to_thread(write_call_log, record, resolved_settings)
            if schema_err is not None:
                if tolerant and _repair_enabled(resolved_settings):
                    return await _repair_async(
                        request,
                        send_request,
                        raw,
                        schema_err,
                        api_key,
                        resolved_settings,
                        http_client,
                        prompt_sha256=prompt_sha256,
                        attempt_num=attempt_num,
                        total_start=total_start,
                    )
                raise schema_err
            assert response is not None
            return response

    raise AssertionError("Unreachable")
