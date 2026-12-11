import base64
import binascii
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from llm_adapter.config import CallerService, ProviderName


class MediaPart(BaseModel):
    """Binary image attachment encoded as base64."""

    model_config = ConfigDict(extra="forbid")

    mime_type: Literal["image/png", "image/jpeg"]
    data_b64: str = Field(min_length=1)

    @field_validator("data_b64")
    @classmethod
    def _validate_data_b64(cls, value: str) -> str:
        try:
            value.encode("ascii")
            base64.b64decode(value, validate=True)
        except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
            raise ValueError("data_b64 must be valid ASCII base64") from exc
        return value


class Message(BaseModel):
    """Single conversation turn with optional multimodal attachments."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str
    attachments: list[MediaPart] = Field(default_factory=list)


class LLMRequest[T: BaseModel](BaseModel):
    """Provider-agnostic structured LLM request."""

    model_config = ConfigDict(extra="forbid")

    provider: ProviderName
    model: str
    messages: list[Message] = Field(min_length=1)
    response_schema: type[T]
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, gt=0)
    timeout_s: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=4, ge=0)
    caller_service: CallerService
    run_id: UUID
    idempotency_key: str | None = None


class TokenUsage(BaseModel):
    """Normalized token accounting and estimated USD cost."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(ge=0)
    estimated_cost_usd: Decimal = Field(max_digits=12, decimal_places=6)
    pricing_version: str


class LLMResponse[T: BaseModel](BaseModel):
    """Validated structured LLM response with accounting and provenance metadata."""

    model_config = ConfigDict(extra="forbid")

    parsed: T
    raw_text: str
    provider: ProviderName
    model: str
    provider_request_id: str | None = None
    usage: TokenUsage
    latency_ms: int = Field(ge=0)
    attempts: int = Field(ge=1)
    prompt_sha256: str


class AdapterError(Exception):
    """Base error raised by llm-adapter."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        retry_after_s: float | None = None,
        provider_request_id: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after_s = retry_after_s
        self.provider_request_id = provider_request_id
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class MissingApiKeyError(AdapterError):
    """Raised lazily when the environment variable for a provider API key is missing."""

    def __init__(self, env_var: str) -> None:
        super().__init__(
            f"Missing required API key environment variable: {env_var}",
            retryable=False,
        )
        self.env_var = env_var


class RateLimitError(AdapterError):
    """Raised when a provider returns HTTP 429 after exhausting retries."""

    def __init__(
        self,
        message: str,
        *,
        retry_after_s: float | None = None,
        provider_request_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            retryable=True,
            retry_after_s=retry_after_s,
            provider_request_id=provider_request_id,
        )


class ProviderTimeoutError(AdapterError):
    """Raised when a provider call times out after exhausting retries."""

    def __init__(
        self,
        message: str,
        *,
        provider_request_id: str | None = None,
    ) -> None:
        super().__init__(message, retryable=True, provider_request_id=provider_request_id)


class ProviderRefusalError(AdapterError):
    """Raised without retrying when the provider refuses or content-filters a request."""

    def __init__(
        self,
        reason: str,
        *,
        provider_request_id: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        super().__init__(
            f"Provider refused request: {reason}",
            retryable=False,
            provider_request_id=provider_request_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        self.reason = reason


class SchemaValidationError(AdapterError):
    """Raised when provider output fails local Pydantic model_validate_json validation."""

    def __init__(
        self,
        validation_detail: str,
        *,
        raw_text: str,
        provider_request_id: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        super().__init__(
            f"Response failed schema validation: {validation_detail}",
            retryable=False,
            provider_request_id=provider_request_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        self.validation_detail = validation_detail
        self.raw_text = raw_text


class ProviderHTTPError(AdapterError):
    """Raised for provider HTTP or transport failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        retryable: bool,
        retry_after_s: float | None = None,
        provider_request_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            retryable=retryable,
            retry_after_s=retry_after_s,
            provider_request_id=provider_request_id,
        )
        self.status_code = status_code


class ProviderUnavailableError(AdapterError):
    """Raised without retrying when a provider is known to be unusable for now.

    Used when the circuit breaker for a provider/model is open after repeated exhausted
    retryable failures, and when a provider reports an exhausted per-day quota.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        model: str = "",
        cooldown_remaining_s: float | None = None,
    ) -> None:
        super().__init__(message, retryable=False)
        self.provider = provider
        self.model = model
        self.cooldown_remaining_s = cooldown_remaining_s


class TruncatedOutputError(AdapterError):
    """Raised without retrying or repairing when the model stopped at its output token limit."""

    def __init__(
        self,
        message: str,
        *,
        raw_text: str = "",
        provider_request_id: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        super().__init__(
            message,
            retryable=False,
            provider_request_id=provider_request_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        self.raw_text = raw_text
