"""Capability-driven structured output: tolerant JSON extraction and repair prompts."""

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from llm_adapter.config import LLMAdapterSettings, ProviderName
from llm_adapter.models import LLMRequest, Message

StructuredMode = Literal["native", "json_prompt"]

_MAX_JSON_START_POSITIONS = 256
_MAX_ECHOED_RESPONSE_CHARS = 20_000
_FENCE_RE = re.compile(r"```[A-Za-z0-9_-]*[ \t]*\r?\n?(.*?)```", re.DOTALL)


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    """Structured-output behaviour a provider/model combination supports."""

    default_mode: StructuredMode
    supports_json_prompt: bool


# Providers whose SDK enforces the response schema natively keep strict native parsing.
# Chat-completions style endpoints without reliable json_schema support are prompted for JSON.
_PROVIDER_CAPABILITIES: dict[ProviderName, ProviderCapabilities] = {
    "openai": ProviderCapabilities(default_mode="native", supports_json_prompt=False),
    "anthropic": ProviderCapabilities(default_mode="native", supports_json_prompt=False),
    "google": ProviderCapabilities(default_mode="native", supports_json_prompt=False),
    "openai_compatible": ProviderCapabilities(
        default_mode="json_prompt", supports_json_prompt=True
    ),
}
_MODE_ALIASES: dict[str, StructuredMode] = {
    "native": "native",
    "json": "json_prompt",
    "json_prompt": "json_prompt",
}


def _parse_overrides(raw: str) -> list[tuple[str, str | None, StructuredMode]]:
    parsed: list[tuple[str, str | None, StructuredMode]] = []
    for entry in raw.split(","):
        target, sep, mode_name = entry.strip().partition("=")
        mode = _MODE_ALIASES.get(mode_name.strip().lower())
        if not sep or mode is None or not target.strip():
            continue
        provider, _, model = target.strip().partition(":")
        parsed.append((provider.strip(), model.strip() or None, mode))
    return parsed


def resolve_structured_mode(
    provider: ProviderName,
    model: str,
    settings: LLMAdapterSettings,
) -> StructuredMode:
    """Pick native or prompted-JSON mode from the capability table plus configured overrides.

    Overrides use ``provider=mode`` or ``provider:model=mode`` entries (mode ``native`` or
    ``json``); a model-specific entry beats a provider entry. A prompted-JSON override is
    ignored for providers whose driver cannot send an unconstrained request.
    """
    capabilities = _PROVIDER_CAPABILITIES[provider]
    mode = capabilities.default_mode
    provider_hit: StructuredMode | None = None
    model_hit: StructuredMode | None = None
    for entry_provider, entry_model, entry_mode in _parse_overrides(
        settings.structured_output_overrides
    ):
        if entry_provider != provider:
            continue
        if entry_model is None:
            provider_hit = entry_mode
        elif entry_model == model:
            model_hit = entry_mode
    mode = model_hit or provider_hit or mode
    if mode == "json_prompt" and not capabilities.supports_json_prompt:
        return "native"
    return mode


def json_instruction(schema_cls: type[BaseModel]) -> str:
    """Return the system instruction that asks for a bare JSON object matching the schema."""
    schema = json.dumps(schema_cls.model_json_schema(), separators=(",", ":"), sort_keys=True)
    return (
        "Respond with exactly one JSON object and nothing else: no prose, no markdown code "
        "fences. The object must satisfy this JSON Schema, including every required "
        f"property:\n{schema}"
    )


def with_json_instruction[T: BaseModel](request: LLMRequest[T]) -> LLMRequest[T]:
    """Return a copy of the request whose system prompt carries the JSON schema instruction."""
    instruction = json_instruction(request.response_schema)
    messages = list(request.messages)
    for index, message in enumerate(messages):
        if message.role == "system":
            messages[index] = message.model_copy(
                update={"content": f"{message.content}\n\n{instruction}"}
            )
            break
    else:
        messages.insert(0, Message(role="system", content=instruction))
    return request.model_copy(update={"messages": messages})


def build_repair_request[T: BaseModel](
    request: LLMRequest[T],
    previous_text: str,
    validation_detail: str,
) -> LLMRequest[T]:
    """Return a copy of the request that shows the invalid reply and the validation error."""
    messages = list(request.messages)
    if previous_text.strip():
        messages.append(
            Message(role="assistant", content=previous_text[:_MAX_ECHOED_RESPONSE_CHARS])
        )
    messages.append(
        Message(
            role="user",
            content=(
                "Your previous response was rejected by schema validation: "
                f"{validation_detail}\nReturn the corrected answer as exactly one JSON object "
                "that satisfies the schema, with no prose and no code fences."
            ),
        )
    )
    return request.model_copy(update={"messages": messages})


def _json_object_slices(text: str) -> list[str]:
    """Return candidate JSON object substrings: whole text, fenced blocks, embedded objects."""
    found: list[str] = []
    stripped = text.strip()
    if stripped.startswith("{"):
        found.append(stripped)
    for match in _FENCE_RE.finditer(text):
        body = match.group(1).strip()
        if body:
            found.append(body)
    decoder = json.JSONDecoder()
    position = text.find("{")
    attempts = 0
    while position != -1 and attempts < _MAX_JSON_START_POSITIONS:
        attempts += 1
        try:
            obj: Any
            obj, end = decoder.raw_decode(text, position)
        except ValueError:
            position = text.find("{", position + 1)
            continue
        if isinstance(obj, dict):
            found.append(text[position:end])
            position = text.find("{", end)
        else:
            position = text.find("{", position + 1)
    return found


def parse_tolerant[T: BaseModel](
    schema_cls: type[T],
    text: str,
) -> tuple[T | None, ValidationError | None, str | None]:
    """Validate the first JSON object in ``text`` that satisfies ``schema_cls``.

    Returns ``(model, None, None)`` on success. On failure returns ``(None, error, note)``
    where ``error`` is the validation error of the first decodable object, or ``note``
    explains that no JSON object was found.
    """
    if not text.strip():
        return None, None, "Response was empty"
    first_error: ValidationError | None = None
    seen: set[str] = set()
    for candidate in _json_object_slices(text):
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            return schema_cls.model_validate_json(candidate), None, None
        except ValidationError as exc:
            if first_error is None and not _is_json_syntax_error(exc):
                first_error = exc
    if first_error is not None:
        return None, first_error, None
    return None, None, "No valid JSON object found in response"


def _is_json_syntax_error(exc: ValidationError) -> bool:
    return all(err["type"] == "json_invalid" for err in exc.errors(include_input=False))
