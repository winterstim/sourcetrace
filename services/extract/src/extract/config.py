from pathlib import Path

from pydantic import Field, SecretStr

from core_verify import DEFAULT_HTML_PAGE_MAX_CHARS
from llm_adapter.config import LLMAdapterSettings, ProviderName
from sourcetrace_platform.config import BasePlatformSettings


class ExtractSettings(BasePlatformSettings):
    """Runtime settings for the extract service."""

    extract_provider: ProviderName = "openai"
    extract_model: str = "gpt-4o-mini"
    extract_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    extract_max_tokens: int = Field(default=4096, gt=0)
    extract_timeout_s: float = Field(default=60.0, gt=0.0)
    extract_max_retries: int = Field(default=4, ge=0)
    extract_max_page_chars: int = Field(default=120_000, gt=0)
    extract_include_page_images: bool = False
    extract_chunking_enabled: bool = True
    extract_chunk_max_chars: int = Field(default=40_000, gt=0)
    extract_chunk_max_pages: int = Field(default=4, gt=0)
    extract_max_pages_selected: int = Field(default=6, gt=0)
    extract_page_score_cutoff: float = Field(default=0.3, ge=0.0, le=1.0)
    extract_optional_field_chunks: int = Field(default=2, ge=1)
    extract_json_repair_retry: bool = True
    extract_html_page_max_chars: int = Field(default=DEFAULT_HTML_PAGE_MAX_CHARS, gt=0)
    extract_requests_per_minute: int = Field(default=0, ge=0)
    extract_retry_backoff_base_s: float = Field(default=1.5, gt=0.0)
    extract_retry_backoff_cap_s: float = Field(default=60.0, gt=0.0)
    extract_retry_max_total_wait_s: float = Field(default=180.0, ge=0.0)
    extract_rate_limit_max_retries: int = Field(default=8, ge=0)
    extract_structured_output_overrides: str = ""
    extract_breaker_failure_threshold: int = Field(default=3, ge=1)
    extract_breaker_cooldown_s: float = Field(default=300.0, ge=0.0)
    extract_gemini_thinking_budget: int | None = Field(default=0, ge=0)

    openai_api_key: SecretStr = SecretStr("")
    anthropic_api_key: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    muse_api_key: SecretStr = SecretStr("")
    model_api_key: SecretStr = SecretStr("")
    muse_base_url: str = "https://api.meta.ai/v1"
    muse_model: str = ""

    def default_manifest_path(self) -> Path:
        """Return the default latest manifest path emitted by ingest-docs."""
        return self.ingest_root() / "manifests" / "latest.manifest.json"

    def to_llm_adapter_settings(self) -> LLMAdapterSettings:
        """Build LLMAdapterSettings derived from these extraction settings."""
        return LLMAdapterSettings(
            env=self.env,
            database_url=self.database_url,
            data_dir=self.data_dir,
            log_level=self.log_level,
            openai_api_key=self.openai_api_key,
            anthropic_api_key=self.anthropic_api_key,
            gemini_api_key=self.gemini_api_key,
            muse_api_key=self.muse_api_key,
            model_api_key=self.model_api_key,
            muse_base_url=self.muse_base_url,
            muse_model=self.muse_model,
            json_repair_retry=self.extract_json_repair_retry,
            requests_per_minute=self.extract_requests_per_minute,
            retry_backoff_base_s=self.extract_retry_backoff_base_s,
            retry_backoff_cap_s=self.extract_retry_backoff_cap_s,
            retry_max_total_wait_s=self.extract_retry_max_total_wait_s,
            rate_limit_max_retries=self.extract_rate_limit_max_retries,
            structured_output_overrides=self.extract_structured_output_overrides,
            breaker_failure_threshold=self.extract_breaker_failure_threshold,
            breaker_cooldown_s=self.extract_breaker_cooldown_s,
            gemini_thinking_budget=self.extract_gemini_thinking_budget,
        )
