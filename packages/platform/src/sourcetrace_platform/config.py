from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlsplit

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class BasePlatformSettings(BaseSettings):
    """Shared platform-level environment settings for all SourceTrace services."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["local", "ci", "prod"] = "local"
    database_url: SecretStr
    data_dir: Path = Path("./data")
    log_level: str = "INFO"


def extract_uri_secrets(raw: str) -> tuple[str, ...]:
    """Extract raw and percent-decoded password from a URI string when present."""
    if "://" not in raw or "@" not in raw:
        return ()
    parsed = urlsplit(raw)
    if not parsed.password:
        return ()
    decoded = unquote(parsed.password)
    if decoded and decoded != parsed.password:
        return (parsed.password, decoded)
    return (parsed.password,)


def collect_secret_values(settings: BasePlatformSettings) -> tuple[str, ...]:
    """Extract all non-empty SecretStr values and embedded URI passwords from settings."""
    found: set[str] = set()
    for field_name in type(settings).model_fields:
        value = getattr(settings, field_name, None)
        if not isinstance(value, SecretStr):
            continue
        raw = value.get_secret_value()
        if not raw:
            continue
        found.add(raw)
        found.update(extract_uri_secrets(raw))
    return tuple(sorted(found, key=len, reverse=True))
