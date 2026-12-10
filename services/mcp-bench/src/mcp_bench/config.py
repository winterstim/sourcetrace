from pathlib import Path

from pydantic import Field, SecretStr

from sourcetrace_platform.config import BasePlatformSettings


class MCPBenchSettings(BasePlatformSettings):
    """Environment settings for mcp-bench with optional database and rendering paths."""

    database_url: SecretStr | None = None  # type: ignore[assignment]
    default_manifest_path: Path = Path("fixtures/golden_bench/manifest.json")
    artifacts_dir: Path = Path("artifacts")
    cli_timeout_s: float = Field(default=120.0, gt=0.0)
    max_refusals: int = Field(default=3, ge=1)
    max_turns: int = Field(default=15, ge=1)
    muse_model: str = ""


def has_database_url(settings: MCPBenchSettings) -> bool:
    """Return True when a non-empty database URL is configured."""
    if settings.database_url is None:
        return False
    return bool(settings.database_url.get_secret_value().strip())
