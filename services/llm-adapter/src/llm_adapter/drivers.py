import base64
import copy
import dataclasses
import json
import re
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, cast

import anthropic
import httpx
import httpx2
import openai
import structlog
from anthropic.types import MessageParam as AnthropicMessageParam
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
from openai.types.responses import (
    ParsedResponse,
    ResponseInputItemParam,
    ResponseInputParam,
)
from pydantic import BaseModel, SecretStr

from llm_adapter.config import LLMAdapterSettings, ProviderName
from llm_adapter.models import (
    LLMRequest,
    Message,
    ProviderHTTPError,
    ProviderRefusalError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
    TruncatedOutputError,
)
from llm_adapter.pacing import limiter_for, retry_hint_from_details, retry_hint_from_text
from llm_adapter.structured import resolve_structured_mode, with_json_instruction
from sourcetrace_platform.config import collect_secret_values
from sourcetrace_platform.http import parse_retry_after
from sourcetrace_platform.logging import redact_secrets

_MAX_COMPAT_SCHEMA_DEPTH = 16
_MAX_COMPAT_SCHEMA_NODES = 500
_FORBIDDEN_ROOT_COMBINATORS = ("anyOf", "oneOf", "allOf")
_GOOGLE_REFUSAL_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "MODEL_ARMOR",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
    }
)
_DAILY_QUOTA_RE = re.compile(r"per[_ ]?day|insufficient_quota", re.I)
_COMPAT_FORMAT_MEMORY: dict[tuple[str, str], int] = {}
_COMPAT_FORMAT_LOCK = threading.Lock()
_RETRYABLE_HTTP_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})

_logger = structlog.get_logger("llm_adapter.drivers")


def reset_compat_format_memory() -> None:
    """Forget which response format worked per (base_url, model)."""
    with _COMPAT_FORMAT_LOCK:
        _COMPAT_FORMAT_MEMORY.clear()


def _is_daily_quota_exhausted(text: str, details: object = None) -> bool:
    """True when a 429 body names a per-day quota (Gemini quotaId ...PerDay...), which a
    retry within the day cannot fix."""
    if _DAILY_QUOTA_RE.search(text):
        return True
    if details:
        try:
            return _DAILY_QUOTA_RE.search(json.dumps(details, default=str)) is not None
        except (TypeError, ValueError):
            return False
    return False


def _names_response_format(exc: Exception) -> bool:
    return "response_format" in str(exc).lower()


def _acquire_extra_slot_sync(request: LLMRequest[Any], settings: LLMAdapterSettings) -> None:
    limiter = limiter_for(request.provider, request.model, settings.requests_per_minute)
    if limiter is not None:
        limiter.acquire()


async def _acquire_extra_slot_async(request: LLMRequest[Any], settings: LLMAdapterSettings) -> None:
    limiter = limiter_for(request.provider, request.model, settings.requests_per_minute)
    if limiter is not None:
        await limiter.aacquire()


@dataclass(frozen=True, slots=True)
class RawProviderResult:
    """Normalized raw provider output prior to local Pydantic JSON validation."""

    raw_text: str
    provider_request_id: str | None
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    total_tokens: int
    model: str
    json_fallback: bool = False


def collect_scrub_secrets(settings: LLMAdapterSettings) -> tuple[str, ...]:
    """Collect raw and stripped secret values from settings for error/log redaction."""
    found = set(collect_secret_values(settings))
    for field_name in type(settings).model_fields:
        value = getattr(settings, field_name, None)
        if isinstance(value, SecretStr):
            stripped = value.get_secret_value().strip()
            if stripped:
                found.add(stripped)
    return tuple(sorted(found, key=len, reverse=True))


def scrub_text(text: str, settings: LLMAdapterSettings) -> str:
    """Scrub secret values and common credential patterns from text."""
    return redact_secrets(text, collect_scrub_secrets(settings))


def _extract_forwarded_timeout(request: httpx2.Request) -> httpx.Timeout | None:
    raw_timeout = request.extensions.get("timeout")
    if isinstance(raw_timeout, dict):
        return httpx.Timeout(
            connect=raw_timeout.get("connect"),
            read=raw_timeout.get("read"),
            write=raw_timeout.get("write"),
            pool=raw_timeout.get("pool"),
        )
    if isinstance(raw_timeout, (int, float)):
        return httpx.Timeout(float(raw_timeout))
    return None


class _Httpx2SyncBridge(httpx2.BaseTransport):
    def __init__(self, client: httpx.Client, secrets: tuple[str, ...]) -> None:
        self._client = client
        self._secrets = secrets

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        timeout = _extract_forwarded_timeout(request)
        req_kwargs: dict[str, Any] = {
            "method": request.method,
            "url": str(request.url),
            "headers": list(request.headers.raw),
            "content": request.read(),
        }
        if timeout is not None:
            req_kwargs["timeout"] = timeout
        try:
            resp = self._client.request(**req_kwargs)
        except httpx.TimeoutException as exc:
            raise httpx2.TimeoutException(
                redact_secrets(str(exc), self._secrets),
                request=request,
            ) from None
        except httpx.TransportError as exc:
            raise httpx2.TransportError(
                redact_secrets(str(exc), self._secrets),
                request=request,
            ) from None
        except httpx.HTTPError as exc:
            raise httpx2.HTTPError(redact_secrets(str(exc), self._secrets)) from None
        return httpx2.Response(
            status_code=resp.status_code,
            headers=list(resp.headers.raw),
            content=resp.content,
        )


class _Httpx2AsyncBridge(httpx2.AsyncBaseTransport):
    def __init__(self, client: httpx.AsyncClient, secrets: tuple[str, ...]) -> None:
        self._client = client
        self._secrets = secrets

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        timeout = _extract_forwarded_timeout(request)
        req_kwargs: dict[str, Any] = {
            "method": request.method,
            "url": str(request.url),
            "headers": list(request.headers.raw),
            "content": request.read(),
        }
        if timeout is not None:
            req_kwargs["timeout"] = timeout
        try:
            resp = await self._client.request(**req_kwargs)
        except httpx.TimeoutException as exc:
            raise httpx2.TimeoutException(
                redact_secrets(str(exc), self._secrets),
                request=request,
            ) from None
        except httpx.TransportError as exc:
            raise httpx2.TransportError(
                redact_secrets(str(exc), self._secrets),
                request=request,
            ) from None
        except httpx.HTTPError as exc:
            raise httpx2.HTTPError(redact_secrets(str(exc), self._secrets)) from None
        return httpx2.Response(
            status_code=resp.status_code,
            headers=list(resp.headers.raw),
            content=resp.content,
        )


def _acquire_sync_http_client(
    http_client: httpx.Client | None,
    timeout_s: float,
) -> tuple[httpx.Client, bool]:
    if http_client is not None:
        return http_client, False
    return httpx.Client(follow_redirects=False, timeout=timeout_s), True


def _acquire_async_http_client(
    http_client: httpx.AsyncClient | None,
    timeout_s: float,
) -> tuple[httpx.AsyncClient, bool]:
    if http_client is not None:
        return http_client, False
    return httpx.AsyncClient(follow_redirects=False, timeout=timeout_s), True


def _wrap_sync_http_client(
    http_client: httpx.Client,
    settings: LLMAdapterSettings,
) -> httpx2.Client:
    return httpx2.Client(
        transport=_Httpx2SyncBridge(http_client, collect_scrub_secrets(settings)),
        timeout=http_client.timeout.read,
    )


def _wrap_async_http_client(
    http_client: httpx.AsyncClient,
    settings: LLMAdapterSettings,
) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(
        transport=_Httpx2AsyncBridge(http_client, collect_scrub_secrets(settings)),
        timeout=http_client.timeout.read,
    )


def _inline_schema_node(
    node: object,
    defs: dict[str, dict[str, Any]],
    active_refs: frozenset[str],
    *,
    depth: int,
    max_depth: int,
    node_count: list[int],
    max_nodes: int,
) -> object:
    if depth > max_depth:
        raise ValueError(f"JSON schema exceeds maximum depth of {max_depth}")
    node_count[0] += 1
    if node_count[0] > max_nodes:
        raise ValueError(f"JSON schema exceeds maximum node budget of {max_nodes}")

    if isinstance(node, list):
        return [
            _inline_schema_node(
                item,
                defs,
                active_refs,
                depth=depth + 1,
                max_depth=max_depth,
                node_count=node_count,
                max_nodes=max_nodes,
            )
            for item in node
        ]
    if not isinstance(node, dict):
        return node

    if "$ref" in node:
        ref = str(node["$ref"])
        prefix = "#/$defs/"
        if not ref.startswith(prefix):
            raise ValueError(f"Unsupported external or non-local JSON schema $ref: {ref}")
        ref_name = ref[len(prefix) :]
        if ref_name in active_refs:
            raise ValueError(
                f"openai_compatible requires flat JSON schemas without recursive $ref ({ref_name})"
            )
        target = defs.get(ref_name)
        if target is None:
            raise ValueError(f"Unresolved JSON schema $ref: {ref}")
        resolved = copy.deepcopy(target)
        for key, val in node.items():
            if key != "$ref":
                resolved[key] = val
        return _inline_schema_node(
            resolved,
            defs,
            active_refs | {ref_name},
            depth=depth + 1,
            max_depth=max_depth,
            node_count=node_count,
            max_nodes=max_nodes,
        )

    return {
        key: _inline_schema_node(
            val,
            defs,
            active_refs,
            depth=depth + 1,
            max_depth=max_depth,
            node_count=node_count,
            max_nodes=max_nodes,
        )
        for key, val in node.items()
        if key != "$defs"
    }


def _reject_root_combinators(schema: dict[str, Any]) -> None:
    for forbidden_root in _FORBIDDEN_ROOT_COMBINATORS:
        if forbidden_root in schema:
            raise ValueError(
                f"openai_compatible requires flat JSON schemas without root {forbidden_root!r}"
            )


def prepare_compat_json_schema(
    schema_cls: type[BaseModel],
    *,
    max_depth: int = _MAX_COMPAT_SCHEMA_DEPTH,
    max_nodes: int = _MAX_COMPAT_SCHEMA_NODES,
) -> dict[str, Any]:
    """Validate and inline a flat JSON schema for openai_compatible endpoints."""
    raw = schema_cls.model_json_schema()
    _reject_root_combinators(raw)
    raw_defs = raw.get("$defs")
    defs = dict(raw_defs) if isinstance(raw_defs, dict) else {}
    inlined = _inline_schema_node(
        raw,
        defs,
        frozenset(),
        depth=0,
        max_depth=max_depth,
        node_count=[0],
        max_nodes=max_nodes,
    )
    if not isinstance(inlined, dict):
        raise ValueError("Prepared JSON schema must be a JSON object")
    _reject_root_combinators(inlined)
    return inlined


def _build_openai_responses_input(messages: list[Message]) -> ResponseInputParam:
    items: list[ResponseInputItemParam] = []
    for msg in messages:
        if not msg.attachments:
            items.append({"role": msg.role, "content": msg.content, "type": "message"})
            continue
        parts: list[Any] = [{"type": "input_text", "text": msg.content}]
        for att in msg.attachments:
            parts.append(
                {
                    "type": "input_image",
                    "image_url": f"data:{att.mime_type};base64,{att.data_b64}",
                    "detail": "auto",
                }
            )
        items.append({"role": msg.role, "content": parts, "type": "message"})
    return items


def _build_chat_messages(messages: list[Message]) -> list[ChatCompletionMessageParam]:
    items: list[ChatCompletionMessageParam] = []
    for msg in messages:
        if not msg.attachments:
            items.append(
                cast(ChatCompletionMessageParam, {"role": msg.role, "content": msg.content})
            )
            continue
        parts: list[dict[str, Any]] = [{"type": "text", "text": msg.content}]
        for att in msg.attachments:
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{att.mime_type};base64,{att.data_b64}"},
                }
            )
        items.append(cast(ChatCompletionMessageParam, {"role": msg.role, "content": parts}))
    return items


def _build_compat_chat_kwargs(
    request: LLMRequest[Any],
    model: str,
    response_format: dict[str, Any] | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": _build_chat_messages(request.messages),
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
    }
    if response_format is not None:
        kwargs["response_format"] = response_format
    return kwargs


def _compat_response_formats(
    request: LLMRequest[Any],
    model: str,
    settings: LLMAdapterSettings,
) -> list[dict[str, Any] | None]:
    """Return response formats to try in order.

    Native mode asks for a strict json_schema first and falls back to json_object. Prompted
    JSON mode never sends a schema constraint: the schema travels in the prompt instead.
    """
    if resolve_structured_mode(request.provider, model, settings) == "json_prompt":
        return [{"type": "json_object"}, None]
    flat_schema = prepare_compat_json_schema(request.response_schema)
    primary_fmt: dict[str, Any] = {
        "type": "json_schema",
        "json_schema": {
            "name": request.response_schema.__name__,
            "strict": True,
            "schema": flat_schema,
        },
    }
    return [primary_fmt, {"type": "json_object"}]


def _build_anthropic_kwargs(request: LLMRequest[Any]) -> dict[str, Any]:
    system_parts: list[str] = []
    chat_messages: list[AnthropicMessageParam] = []
    for msg in request.messages:
        if msg.role == "system":
            if msg.content:
                system_parts.append(msg.content)
            continue
        if not msg.attachments:
            chat_messages.append(
                cast(AnthropicMessageParam, {"role": msg.role, "content": msg.content})
            )
            continue
        blocks: list[Any] = [{"type": "text", "text": msg.content}]
        for att in msg.attachments:
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": att.mime_type,
                        "data": att.data_b64,
                    },
                }
            )
        chat_messages.append(cast(AnthropicMessageParam, {"role": msg.role, "content": blocks}))

    schema = anthropic.transform_schema(request.response_schema)
    # anthropic>=2.19 removed temperature from Messages.create
    kwargs: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "messages": chat_messages,
        "output_config": {"format": {"type": "json_schema", "schema": schema}},
    }
    if system_parts:
        kwargs["system"] = "\n\n".join(system_parts)
    return kwargs


def _build_google_request_args(
    request: LLMRequest[Any],
    thinking_budget: int | None = None,
) -> tuple[list[genai_types.Content], genai_types.GenerateContentConfig]:
    system_parts: list[str] = []
    contents: list[genai_types.Content] = []
    for msg in request.messages:
        if msg.role == "system":
            if msg.content:
                system_parts.append(msg.content)
            continue
        role = "model" if msg.role == "assistant" else "user"
        parts: list[genai_types.Part] = [genai_types.Part.from_text(text=msg.content)]
        for att in msg.attachments:
            parts.append(
                genai_types.Part.from_bytes(
                    data=base64.b64decode(att.data_b64),
                    mime_type=att.mime_type,
                )
            )
        contents.append(genai_types.Content(role=role, parts=parts))

    config = genai_types.GenerateContentConfig(
        system_instruction="\n\n".join(system_parts) if system_parts else None,
        temperature=request.temperature,
        max_output_tokens=request.max_tokens,
        response_mime_type="application/json",
        response_json_schema=request.response_schema.model_json_schema(),
        thinking_config=(
            genai_types.ThinkingConfig(thinking_budget=thinking_budget)
            if thinking_budget is not None
            else None
        ),
    )
    return contents, config


def _extract_openai_responses_result(
    response: ParsedResponse[Any],
    model: str,
    settings: LLMAdapterSettings,
) -> RawProviderResult:
    usage = response.usage
    input_tokens = usage.input_tokens if usage else 0
    output_tokens = usage.output_tokens if usage else 0
    cached_tokens = (
        usage.input_tokens_details.cached_tokens
        if usage and usage.input_tokens_details and usage.input_tokens_details.cached_tokens
        else 0
    )
    total_tokens = usage.total_tokens if usage else (input_tokens + output_tokens)

    for item in response.output or []:
        if item.type == "message":
            for content_item in item.content or []:
                if content_item.type == "refusal":
                    raise ProviderRefusalError(
                        scrub_text(content_item.refusal, settings),
                        provider_request_id=response.id,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    )

    if (
        response.status == "incomplete"
        and response.incomplete_details is not None
        and response.incomplete_details.reason == "content_filter"
    ):
        raise ProviderRefusalError(
            "content_filter",
            provider_request_id=response.id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    if (
        response.status == "incomplete"
        and response.incomplete_details is not None
        and response.incomplete_details.reason == "max_output_tokens"
    ):
        raise TruncatedOutputError(
            "Model output was cut off at the max output token limit",
            raw_text=response.output_text or "",
            provider_request_id=response.id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    return RawProviderResult(
        raw_text=response.output_text or "",
        provider_request_id=response.id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_tokens,
        total_tokens=total_tokens,
        model=model,
    )


def _extract_chat_completion_result(
    completion: ChatCompletion,
    model: str,
    settings: LLMAdapterSettings,
) -> RawProviderResult:
    usage = completion.usage
    input_tokens = usage.prompt_tokens if usage else 0
    output_tokens = usage.completion_tokens if usage else 0
    cached_tokens = (
        usage.prompt_tokens_details.cached_tokens
        if usage and usage.prompt_tokens_details and usage.prompt_tokens_details.cached_tokens
        else 0
    )
    total_tokens = usage.total_tokens if usage else (input_tokens + output_tokens)

    if not completion.choices:
        raise ProviderHTTPError(
            "Provider returned empty choices list",
            status_code=502,
            retryable=True,
            provider_request_id=completion.id,
        )

    choice = completion.choices[0]
    if choice.message.refusal:
        raise ProviderRefusalError(
            scrub_text(choice.message.refusal, settings),
            provider_request_id=completion.id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
    if choice.finish_reason == "content_filter":
        raise ProviderRefusalError(
            "content_filter",
            provider_request_id=completion.id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    if choice.finish_reason == "length":
        raise TruncatedOutputError(
            "Model output was cut off at the max output token limit",
            raw_text=choice.message.content or "",
            provider_request_id=completion.id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    return RawProviderResult(
        raw_text=choice.message.content or "",
        provider_request_id=completion.id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_tokens,
        total_tokens=total_tokens,
        model=model,
    )


def _extract_anthropic_result(
    message: anthropic.types.Message,
    model: str,
    settings: LLMAdapterSettings,
) -> RawProviderResult:
    cache_read = message.usage.cache_read_input_tokens or 0
    input_tokens = message.usage.input_tokens + cache_read
    output_tokens = message.usage.output_tokens
    total_tokens = input_tokens + output_tokens

    text_chunks = [block.text for block in message.content if block.type == "text"]
    raw_text = "".join(text_chunks)

    if message.stop_reason == "refusal":
        reason = scrub_text(raw_text.strip() or "refusal", settings)
        raise ProviderRefusalError(
            reason,
            provider_request_id=message.id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    if message.stop_reason == "max_tokens":
        raise TruncatedOutputError(
            "Model output was cut off at the max output token limit",
            raw_text=raw_text,
            provider_request_id=message.id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    return RawProviderResult(
        raw_text=raw_text,
        provider_request_id=message.id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cache_read,
        total_tokens=total_tokens,
        model=model,
    )


def _extract_google_result(
    response: genai_types.GenerateContentResponse,
    model: str,
    settings: LLMAdapterSettings,
) -> RawProviderResult:
    um = response.usage_metadata
    input_tokens = (um.prompt_token_count or 0) if um else 0
    output_tokens = (um.candidates_token_count or 0) if um else 0
    cached_tokens = (um.cached_content_token_count or 0) if um else 0
    total_tokens = (um.total_token_count or (input_tokens + output_tokens)) if um else 0
    request_id = response.response_id

    if response.prompt_feedback and response.prompt_feedback.block_reason:
        block_name = response.prompt_feedback.block_reason.name
        if block_name != "BLOCKED_REASON_UNSPECIFIED":
            raise ProviderRefusalError(
                scrub_text(block_name, settings),
                provider_request_id=request_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

    if response.candidates:
        finish_reason = response.candidates[0].finish_reason
        if finish_reason and finish_reason.name in _GOOGLE_REFUSAL_FINISH_REASONS:
            raise ProviderRefusalError(
                scrub_text(finish_reason.name, settings),
                provider_request_id=request_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        if finish_reason and finish_reason.name == "MAX_TOKENS":
            raise TruncatedOutputError(
                "Model output was cut off at the max output token limit",
                raw_text=response.text or "",
                provider_request_id=request_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

    return RawProviderResult(
        raw_text=response.text or "",
        provider_request_id=request_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_tokens,
        total_tokens=total_tokens,
        model=model,
    )


def _raise_mapped_sdk_error(
    exc: Exception,
    settings: LLMAdapterSettings,
    *,
    timeout_cls: type[Exception],
    connection_cls: type[Exception],
    rate_limit_cls: type[Exception],
    status_cls: type[Exception],
) -> None:
    scrubbed = scrub_text(str(exc), settings)
    if isinstance(exc, timeout_cls):
        raise ProviderTimeoutError(scrubbed) from None
    if isinstance(exc, connection_cls):
        raise ProviderHTTPError(scrubbed, status_code=503, retryable=True) from None
    if isinstance(exc, rate_limit_cls):
        if _is_daily_quota_exhausted(scrubbed):
            raise ProviderUnavailableError(
                f"Provider quota exhausted for the day: {scrubbed}"
            ) from None
        resp = getattr(exc, "response", None)
        retry_after = parse_retry_after(resp.headers.get("Retry-After")) if resp else None
        if retry_after is None:
            retry_after = retry_hint_from_text(scrubbed)
        raise RateLimitError(
            scrubbed,
            retry_after_s=retry_after,
            provider_request_id=getattr(exc, "request_id", None),
        ) from None
    if isinstance(exc, status_cls):
        resp = getattr(exc, "response", None)
        retry_after = parse_retry_after(resp.headers.get("Retry-After")) if resp else None
        status_code = int(getattr(exc, "status_code", 500))
        retryable = status_code in _RETRYABLE_HTTP_STATUS_CODES or status_code >= 500
        raise ProviderHTTPError(
            scrubbed,
            status_code=status_code,
            retryable=retryable,
            retry_after_s=retry_after,
            provider_request_id=getattr(exc, "request_id", None),
        ) from None
    raise ProviderHTTPError(scrubbed, status_code=500, retryable=False) from None


def _raise_mapped_openai_error(exc: openai.OpenAIError, settings: LLMAdapterSettings) -> None:
    _raise_mapped_sdk_error(
        exc,
        settings,
        timeout_cls=openai.APITimeoutError,
        connection_cls=openai.APIConnectionError,
        rate_limit_cls=openai.RateLimitError,
        status_cls=openai.APIStatusError,
    )


def _raise_mapped_anthropic_error(
    exc: anthropic.AnthropicError,
    settings: LLMAdapterSettings,
) -> None:
    _raise_mapped_sdk_error(
        exc,
        settings,
        timeout_cls=anthropic.APITimeoutError,
        connection_cls=anthropic.APIConnectionError,
        rate_limit_cls=anthropic.RateLimitError,
        status_cls=anthropic.APIStatusError,
    )


def _raise_mapped_google_error(exc: Exception, settings: LLMAdapterSettings) -> None:
    scrubbed = scrub_text(str(exc), settings)
    if isinstance(exc, (httpx.TimeoutException, httpx2.TimeoutException)):
        raise ProviderTimeoutError(scrubbed) from None
    if isinstance(exc, (httpx.TransportError, httpx2.TransportError)):
        raise ProviderHTTPError(scrubbed, status_code=503, retryable=True) from None
    if isinstance(exc, genai_errors.APIError):
        headers = getattr(exc.response, "headers", None)
        retry_after = parse_retry_after(headers.get("Retry-After")) if headers is not None else None
        if retry_after is None:
            retry_after = retry_hint_from_details(getattr(exc, "details", None))
        if retry_after is None:
            retry_after = retry_hint_from_text(scrubbed)
        status_code = exc.code or 500
        if status_code == 429:
            if _is_daily_quota_exhausted(scrubbed, getattr(exc, "details", None)):
                raise ProviderUnavailableError(
                    f"Provider quota exhausted for the day: {scrubbed}"
                ) from None
            raise RateLimitError(scrubbed, retry_after_s=retry_after) from None
        retryable = status_code in _RETRYABLE_HTTP_STATUS_CODES or status_code >= 500
        raise ProviderHTTPError(
            scrubbed,
            status_code=status_code,
            retryable=retryable,
            retry_after_s=retry_after,
        ) from None
    raise ProviderHTTPError(scrubbed, status_code=500, retryable=False) from None


def resolve_log_model(request: LLMRequest[Any], settings: LLMAdapterSettings) -> str:
    """Resolve the model name for failure logging consistently across providers."""
    fallback = settings.llm_model.strip() if request.provider == settings.llm_provider else ""
    return request.model.strip() or fallback or "unknown"


def _resolve_compat_model(request: LLMRequest[Any], settings: LLMAdapterSettings) -> str:
    model = request.model.strip() or settings.llm_model.strip()
    if not model:
        raise ValueError("Model must be specified for openai_compatible (or set LLM_MODEL)")
    return model


def _compat_base_url(settings: LLMAdapterSettings) -> str:
    base_url = settings.llm_base_url.strip()
    if not base_url:
        raise ValueError("LLM_BASE_URL is required for openai_compatible")
    return base_url


def _call_openai_sync(
    request: LLMRequest[Any],
    api_key: str,
    settings: LLMAdapterSettings,
    http_client: httpx.Client | None,
) -> RawProviderResult:
    raw_http, owned = _acquire_sync_http_client(http_client, request.timeout_s)
    client = openai.OpenAI(
        api_key=api_key,
        timeout=request.timeout_s,
        max_retries=0,
        http_client=_wrap_sync_http_client(raw_http, settings),
    )
    try:
        response = client.responses.parse(
            model=request.model,
            input=_build_openai_responses_input(request.messages),
            text_format=request.response_schema,
            parse_as=None,
            temperature=request.temperature,
            max_output_tokens=request.max_tokens,
        )
    except openai.OpenAIError as exc:
        _raise_mapped_openai_error(exc, settings)
    finally:
        client.close()
        if owned:
            raw_http.close()
    return _extract_openai_responses_result(response, request.model, settings)


async def _call_openai_async(
    request: LLMRequest[Any],
    api_key: str,
    settings: LLMAdapterSettings,
    http_client: httpx.AsyncClient | None,
) -> RawProviderResult:
    raw_http, owned = _acquire_async_http_client(http_client, request.timeout_s)
    client = openai.AsyncOpenAI(
        api_key=api_key,
        timeout=request.timeout_s,
        max_retries=0,
        http_client=_wrap_async_http_client(raw_http, settings),
    )
    try:
        response = await client.responses.parse(
            model=request.model,
            input=_build_openai_responses_input(request.messages),
            text_format=request.response_schema,
            parse_as=None,
            temperature=request.temperature,
            max_output_tokens=request.max_tokens,
        )
    except openai.OpenAIError as exc:
        _raise_mapped_openai_error(exc, settings)
    finally:
        await client.close()
        if owned:
            await raw_http.aclose()
    return _extract_openai_responses_result(response, request.model, settings)


def _call_openai_compatible_sync(
    request: LLMRequest[Any],
    api_key: str,
    settings: LLMAdapterSettings,
    http_client: httpx.Client | None,
) -> RawProviderResult:
    model = _resolve_compat_model(request, settings)
    formats = _compat_response_formats(request, model, settings)
    fallback_request = (
        request
        if resolve_structured_mode(request.provider, model, settings) == "json_prompt"
        else with_json_instruction(request)
    )
    raw_http, owned = _acquire_sync_http_client(http_client, request.timeout_s)
    client = openai.OpenAI(
        api_key=api_key,
        base_url=_compat_base_url(settings),
        timeout=request.timeout_s,
        max_retries=0,
        http_client=_wrap_sync_http_client(raw_http, settings),
    )
    memory_key = (_compat_base_url(settings), model)
    with _COMPAT_FORMAT_LOCK:
        start = min(_COMPAT_FORMAT_MEMORY.get(memory_key, 0), len(formats) - 1)
    try:
        for position in range(start, len(formats)):
            response_format = formats[position]
            if position > start:
                # The caller already took a slot for the first request only.
                _acquire_extra_slot_sync(request, settings)
            try:
                completion = client.chat.completions.create(
                    **_build_compat_chat_kwargs(
                        request if position == 0 else fallback_request, model, response_format
                    )
                )
            except openai.BadRequestError as exc:
                if position == len(formats) - 1 or not _names_response_format(exc):
                    raise
                _logger.warning("openai_compatible_json_schema_fallback", model=model)
                continue
            with _COMPAT_FORMAT_LOCK:
                _COMPAT_FORMAT_MEMORY[memory_key] = position
            break
    except openai.OpenAIError as exc:
        _raise_mapped_openai_error(exc, settings)
    finally:
        client.close()
        if owned:
            raw_http.close()
    return dataclasses.replace(
        _extract_chat_completion_result(completion, model, settings),
        json_fallback=position > 0,
    )


async def _call_openai_compatible_async(
    request: LLMRequest[Any],
    api_key: str,
    settings: LLMAdapterSettings,
    http_client: httpx.AsyncClient | None,
) -> RawProviderResult:
    model = _resolve_compat_model(request, settings)
    formats = _compat_response_formats(request, model, settings)
    fallback_request = (
        request
        if resolve_structured_mode(request.provider, model, settings) == "json_prompt"
        else with_json_instruction(request)
    )
    raw_http, owned = _acquire_async_http_client(http_client, request.timeout_s)
    client = openai.AsyncOpenAI(
        api_key=api_key,
        base_url=_compat_base_url(settings),
        timeout=request.timeout_s,
        max_retries=0,
        http_client=_wrap_async_http_client(raw_http, settings),
    )
    memory_key = (_compat_base_url(settings), model)
    with _COMPAT_FORMAT_LOCK:
        start = min(_COMPAT_FORMAT_MEMORY.get(memory_key, 0), len(formats) - 1)
    try:
        for position in range(start, len(formats)):
            response_format = formats[position]
            if position > start:
                # The caller already took a slot for the first request only.
                await _acquire_extra_slot_async(request, settings)
            try:
                completion = await client.chat.completions.create(
                    **_build_compat_chat_kwargs(
                        request if position == 0 else fallback_request, model, response_format
                    )
                )
            except openai.BadRequestError as exc:
                if position == len(formats) - 1 or not _names_response_format(exc):
                    raise
                _logger.warning("openai_compatible_json_schema_fallback", model=model)
                continue
            with _COMPAT_FORMAT_LOCK:
                _COMPAT_FORMAT_MEMORY[memory_key] = position
            break
    except openai.OpenAIError as exc:
        _raise_mapped_openai_error(exc, settings)
    finally:
        await client.close()
        if owned:
            await raw_http.aclose()
    return dataclasses.replace(
        _extract_chat_completion_result(completion, model, settings),
        json_fallback=position > 0,
    )


def _call_anthropic_sync(
    request: LLMRequest[Any],
    api_key: str,
    settings: LLMAdapterSettings,
    http_client: httpx.Client | None,
) -> RawProviderResult:
    kwargs = _build_anthropic_kwargs(request)
    raw_http, owned = _acquire_sync_http_client(http_client, request.timeout_s)
    client = anthropic.Anthropic(
        api_key=api_key,
        timeout=request.timeout_s,
        max_retries=0,
        http_client=_wrap_sync_http_client(raw_http, settings),
    )
    try:
        message = client.messages.create(**kwargs)
    except anthropic.AnthropicError as exc:
        _raise_mapped_anthropic_error(exc, settings)
    finally:
        client.close()
        if owned:
            raw_http.close()
    return _extract_anthropic_result(message, request.model, settings)


async def _call_anthropic_async(
    request: LLMRequest[Any],
    api_key: str,
    settings: LLMAdapterSettings,
    http_client: httpx.AsyncClient | None,
) -> RawProviderResult:
    kwargs = _build_anthropic_kwargs(request)
    raw_http, owned = _acquire_async_http_client(http_client, request.timeout_s)
    client = anthropic.AsyncAnthropic(
        api_key=api_key,
        timeout=request.timeout_s,
        max_retries=0,
        http_client=_wrap_async_http_client(raw_http, settings),
    )
    try:
        message = await client.messages.create(**kwargs)
    except anthropic.AnthropicError as exc:
        _raise_mapped_anthropic_error(exc, settings)
    finally:
        await client.close()
        if owned:
            await raw_http.aclose()
    return _extract_anthropic_result(message, request.model, settings)


def _call_google_sync(
    request: LLMRequest[Any],
    api_key: str,
    settings: LLMAdapterSettings,
    http_client: httpx.Client | None,
) -> RawProviderResult:
    contents, config = _build_google_request_args(request, settings.thinking_budget)
    raw_http, owned = _acquire_sync_http_client(http_client, request.timeout_s)
    http_options = genai_types.HttpOptions(
        timeout=max(1, int(request.timeout_s * 1000)),
        retry_options=genai_types.HttpRetryOptions(attempts=1),
        httpx_client=raw_http,
    )
    client = genai.Client(api_key=api_key, http_options=http_options)
    try:
        response = client.models.generate_content(
            model=request.model,
            contents=cast(Any, contents),
            config=config,
        )
    except (genai_errors.APIError, httpx.HTTPError, httpx2.HTTPError) as exc:
        _raise_mapped_google_error(exc, settings)
    finally:
        client.close()
        if owned:
            raw_http.close()
    return _extract_google_result(response, request.model, settings)


async def _call_google_async(
    request: LLMRequest[Any],
    api_key: str,
    settings: LLMAdapterSettings,
    http_client: httpx.AsyncClient | None,
) -> RawProviderResult:
    contents, config = _build_google_request_args(request, settings.thinking_budget)
    raw_http, owned = _acquire_async_http_client(http_client, request.timeout_s)
    http_options = genai_types.HttpOptions(
        timeout=max(1, int(request.timeout_s * 1000)),
        retry_options=genai_types.HttpRetryOptions(attempts=1),
        httpx_async_client=raw_http,
    )
    client = genai.Client(api_key=api_key, http_options=http_options)
    try:
        response = await client.aio.models.generate_content(
            model=request.model,
            contents=cast(Any, contents),
            config=config,
        )
    except (genai_errors.APIError, httpx.HTTPError, httpx2.HTTPError) as exc:
        _raise_mapped_google_error(exc, settings)
    finally:
        await client.aio.aclose()
        if owned:
            await raw_http.aclose()
    return _extract_google_result(response, request.model, settings)


SyncDriverFn = Callable[
    [LLMRequest[Any], str, LLMAdapterSettings, httpx.Client | None],
    RawProviderResult,
]
AsyncDriverFn = Callable[
    [LLMRequest[Any], str, LLMAdapterSettings, httpx.AsyncClient | None],
    Awaitable[RawProviderResult],
]

_DRIVERS: dict[ProviderName, SyncDriverFn] = {
    "openai": _call_openai_sync,
    "openai_compatible": _call_openai_compatible_sync,
    "anthropic": _call_anthropic_sync,
    "google": _call_google_sync,
}

_ASYNC_DRIVERS: dict[ProviderName, AsyncDriverFn] = {
    "openai": _call_openai_async,
    "openai_compatible": _call_openai_compatible_async,
    "anthropic": _call_anthropic_async,
    "google": _call_google_async,
}


def dispatch_sync(
    request: LLMRequest[Any],
    api_key: str,
    settings: LLMAdapterSettings,
    http_client: httpx.Client | None = None,
) -> RawProviderResult:
    """Invoke the synchronous driver for the requested provider."""
    driver = _DRIVERS[request.provider]
    return driver(request, api_key, settings, http_client)


async def dispatch_async(
    request: LLMRequest[Any],
    api_key: str,
    settings: LLMAdapterSettings,
    http_client: httpx.AsyncClient | None = None,
) -> RawProviderResult:
    """Invoke the asynchronous driver for the requested provider."""
    driver = _ASYNC_DRIVERS[request.provider]
    return await driver(request, api_key, settings, http_client)
