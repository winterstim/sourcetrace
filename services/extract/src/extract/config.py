from pathlib import Path

from pydantic import Field, SecretStr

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
    extract_max_pages_selected: int = Field(default=12, gt=0)
    extract_json_repair_retry: bool = True
    extract_structured_output_overrides: str = ""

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
            structured_output_overrides=self.extract_structured_output_overrides,
        )
