from pathlib import Path

from llm_adapter.config import ProviderName
from sourcetrace_platform.config import BasePlatformSettings


class CleanReconcileSettings(BasePlatformSettings):
    """Runtime settings for the clean-reconcile service."""

    llm_provider: ProviderName = "openai"
    llm_model: str = "gpt-4o-mini"
    schema_name: str = "company_ledger"
    schema_version: str = "v1"
    default_locale: str = "en_GB"
    max_input_bytes: int = 50 * 1024 * 1024

    def staging_dir(self) -> Path:
        """Return the DuckDB staging directory under DATA_DIR."""
        return self.data_dir / "staging" / "clean_reconcile"
