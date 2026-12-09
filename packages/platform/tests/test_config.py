import platform
from pathlib import Path

import httpx
import psycopg
import pydantic
import pytest
from pydantic import SecretStr, ValidationError

import sourcetrace_platform
from sourcetrace_platform.config import BasePlatformSettings, collect_secret_values


class _ChildSettings(BasePlatformSettings):
    openai_api_key: SecretStr | None = None
    custom_token: SecretStr | None = None
    empty_token: SecretStr | None = None


def test_stdlib_platform_not_shadowed() -> None:
    assert callable(platform.system)
    assert callable(platform.machine)
    assert isinstance(platform.system(), str)
    assert hasattr(httpx, "Client")
    assert hasattr(psycopg, "connect")
    assert hasattr(pytest, "fixture")
    assert hasattr(pydantic, "BaseModel")
    assert hasattr(sourcetrace_platform, "BasePlatformSettings")


def test_collect_secret_values_extracts_secret_and_uri_password() -> None:
    settings = _ChildSettings(
        env="ci",
        database_url=SecretStr("postgres://appuser:dbpass987@localhost:5432/sourcetrace"),
        openai_api_key=SecretStr("sk-test123456"),
        custom_token=SecretStr("custom-val-xyz"),
        empty_token=SecretStr(""),
    )
    secrets = collect_secret_values(settings)
    assert "postgres://appuser:dbpass987@localhost:5432/sourcetrace" in secrets
    assert "dbpass987" in secrets
    assert "sk-test123456" in secrets
    assert "custom-val-xyz" in secrets
    assert "" not in secrets
    assert secrets == tuple(sorted(secrets, key=len, reverse=True))


def test_collect_secret_values_ignores_uri_without_password() -> None:
    settings = BasePlatformSettings(
        env="ci",
        database_url=SecretStr("postgres://appuser@localhost:5432/sourcetrace"),
    )
    secrets = collect_secret_values(settings)
    assert secrets == ("postgres://appuser@localhost:5432/sourcetrace",)


def test_collect_secret_values_extracts_percent_encoded_uri_password() -> None:
    settings = BasePlatformSettings(
        env="ci",
        database_url=SecretStr("postgres://appuser:p%40ss%23123@localhost:5432/sourcetrace"),
    )
    secrets = collect_secret_values(settings)
    assert "p%40ss%23123" in secrets
    assert "p@ss#123" in secrets


def test_missing_database_url_raises_validation_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValidationError, match="database_url"):
        BasePlatformSettings(_env_file=None)  # type: ignore[call-arg]


def test_invalid_env_value_raises_validation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgres://postgres:postgres@localhost:5432/db")
    monkeypatch.setenv("ENV", "staging")

    with pytest.raises(ValidationError, match="env"):
        BasePlatformSettings(_env_file=None)  # type: ignore[call-arg]


def test_settings_defaults_dotenv_loading_and_extra_ignored(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    (tmp_path / ".env").write_text(
        "DATABASE_URL=postgres://dotenv_user:dotenv_pw@localhost:5432/app\n"
        "UNRELATED_EXTRA_KEY=ignored\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    settings = BasePlatformSettings()  # type: ignore[call-arg]
    assert settings.env == "local"
    assert settings.data_dir == Path("./data")
    assert settings.log_level == "INFO"
    assert "dotenv_pw" not in repr(settings)
    assert "dotenv_pw" not in str(settings)
    assert settings.database_url.get_secret_value().endswith("/app")
    assert not hasattr(settings, "unrelated_extra_key")
