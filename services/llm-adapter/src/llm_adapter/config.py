from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator

from sourcetrace_platform.config import BasePlatformSettings

ProviderName = Literal["openai", "anthropic", "google", "openai_compatible"]
CallerService = Literal["extract", "clean-reconcile", "mcp-bench", "llm-adapter"]

_LOCALHOST_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class LLMAdapterSettings(BasePlatformSettings):
    """Environment settings for llm-adapter, keeping the API key and DB optional at import."""

    database_url: SecretStr | None = None  # type: ignore[assignment]
    llm_provider: ProviderName = "openai"
    llm_model: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_base_url: str = ""
    structured_output_overrides: str = ""
    json_repair_retry: bool = True
    requests_per_minute: int = Field(default=0, ge=0)
    retry_backoff_base_s: float = Field(default=1.5, gt=0.0)
    retry_backoff_cap_s: float = Field(default=60.0, gt=0.0)
    retry_max_total_wait_s: float = Field(default=180.0, ge=0.0)
    rate_limit_max_retries: int | None = Field(default=None, ge=0)
    breaker_failure_threshold: int = Field(default=3, ge=1)
    breaker_cooldown_s: float = Field(default=300.0, ge=0.0)
    thinking_budget: int | None = Field(default=0, ge=0)

    @field_validator("llm_base_url")
    @classmethod
    def _validate_llm_base_url(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            return ""
        parsed = urlsplit(stripped)
        if not parsed.netloc or not parsed.hostname:
            raise ValueError("llm_base_url must be a valid URL with a host")
        if parsed.scheme == "https":
            return stripped
        if parsed.scheme == "http" and parsed.hostname in _LOCALHOST_HOSTS:
            return stripped
        raise ValueError("llm_base_url must use https:// (http:// is allowed only for localhost)")


def resolve_api_key(settings: LLMAdapterSettings) -> str:
    """Resolve the API key lazily at call time or raise MissingApiKeyError."""
    from llm_adapter.models import MissingApiKeyError

    key = settings.llm_api_key.get_secret_value().strip()
    if key:
        return key
    raise MissingApiKeyError("LLM_API_KEY")


def has_database_url(settings: LLMAdapterSettings) -> bool:
    """Return True when a non-empty database_url is configured."""
    if settings.database_url is None:
        return False
    return bool(settings.database_url.get_secret_value().strip())
