import math
from collections.abc import Callable
from pathlib import Path

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from registry_sync.models import (
    SourceName,
    SyncTarget,
    normalize_cik,
    normalize_company_number,
)
from sourcetrace_platform.config import BasePlatformSettings

DEFAULT_MAX_RESPONSE_BYTES = 50 * 1024 * 1024


class RegistrySyncSettings(BasePlatformSettings):
    """Environment configuration for registry-sync rate limits and source credentials."""

    sec_user_agent: SecretStr = SecretStr("")
    companies_house_api_key: SecretStr = SecretStr("")
    sec_max_rps: float = 8.0
    ch_max_per_5min: int = 540
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES

    @field_validator("sec_max_rps")
    @classmethod
    def _validate_sec_max_rps(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("sec_max_rps must be a positive finite number")
        return value

    @field_validator("ch_max_per_5min")
    @classmethod
    def _validate_ch_max_per_5min(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("ch_max_per_5min must be positive")
        return value

    @field_validator("max_response_bytes")
    @classmethod
    def _validate_max_response_bytes(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("max_response_bytes must be positive")
        return value


_ENTITY_ID_NORMALIZERS: dict[str, Callable[[str], str]] = {
    "sec_edgar": normalize_cik,
    "companies_house": normalize_company_number,
}


class WatchlistEntityConfig(BaseModel):
    """Validated watchlist entry for a single external corporate identifier."""

    model_config = ConfigDict(extra="forbid")

    source: SourceName
    external_id: str

    @model_validator(mode="after")
    def _normalize_external_id(self) -> "WatchlistEntityConfig":
        normalizer = _ENTITY_ID_NORMALIZERS.get(self.source)
        if normalizer is None:
            raise ValueError(f"Unsupported watchlist source: {self.source!r}")
        self.external_id = normalizer(self.external_id)
        return self


class WatchlistConfig(BaseModel):
    """Validated watchlist YAML schema specifying entities and XBRL concept allowlist."""

    model_config = ConfigDict(extra="forbid")

    entities: list[WatchlistEntityConfig] = Field(min_length=1)
    xbrl_concepts: list[str] = Field(min_length=1)

    @field_validator("xbrl_concepts")
    @classmethod
    def _clean_concepts(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError("xbrl_concepts must contain at least one non-empty concept")
        return cleaned

    def to_targets(self, source_filter: str = "all") -> list[SyncTarget]:
        """Convert watchlist entries to deduplicated SyncTarget items filtered by source."""
        seen: set[SyncTarget] = set()
        targets: list[SyncTarget] = []
        for entry in self.entities:
            if source_filter != "all" and entry.source != source_filter:
                continue
            target = SyncTarget(source=entry.source, external_id=entry.external_id)
            if target not in seen:
                seen.add(target)
                targets.append(target)
        return targets


def default_watchlist_path() -> Path:
    """Locate the default config/watchlist.yaml relative to the registry-sync service root."""
    return Path(__file__).resolve().parents[2] / "config" / "watchlist.yaml"


def load_watchlist(path: Path | None = None) -> WatchlistConfig:
    """Load and validate the watchlist YAML configuration."""
    target_path = path if path is not None else default_watchlist_path()
    raw_text = target_path.read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw_text)
    return WatchlistConfig.model_validate(loaded)
