from pathlib import Path

from pydantic import Field, SecretStr

from sourcetrace_platform.config import BasePlatformSettings

DEFAULT_MAX_BUNDLE_BYTES = 50 * 1024 * 1024


class ReportSettings(BasePlatformSettings):
    """Runtime settings for the report service."""

    dist_dir: Path = Path("dist")
    build_dir: Path = Path("build")
    pages_dir: Path | None = None
    max_bundle_bytes: int = Field(default=DEFAULT_MAX_BUNDLE_BYTES, gt=0)
    site_base_url: str = ""
    google_service_account_json: SecretStr = SecretStr("")
    google_sheet_id: str = ""
    scan_allowlist: tuple[str, ...] = ()

    def pages_source_dir(self) -> Path:
        """Return the directory holding rendered page PNGs."""
        if self.pages_dir is not None:
            return self.pages_dir
        return self.data_dir / "artifacts" / "pages"
