from pathlib import Path

from pydantic import SecretStr

from sourcetrace_platform.config import BasePlatformSettings


class IngestDocsSettings(BasePlatformSettings):
    """Runtime settings for the ingest-docs service."""

    sec_user_agent: SecretStr = SecretStr("")
    edgar_max_rps: float = 8.0

    def ingest_root(self) -> Path:
        """Return the base directory for ingest-docs artifacts under DATA_DIR."""
        return self.data_dir / "ingest_docs"


def require_sec_user_agent(settings: IngestDocsSettings) -> str:
    """Validate that a non-empty SEC User-Agent is configured without exposing its value."""
    user_agent = settings.sec_user_agent.get_secret_value().strip()
    if not user_agent:
        raise ValueError("SEC_USER_AGENT must be set to a non-empty value for EDGAR requests")
    return user_agent
