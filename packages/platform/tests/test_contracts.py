import inspect
from pathlib import Path
from typing import Any, Literal, get_args, get_origin
from uuid import uuid4

import httpx
import psycopg
import pytest
from pydantic import SecretStr
from pydantic_settings import BaseSettings

import sourcetrace_platform
from platform_cli.__main__ import build_parser
from sourcetrace_platform.config import BasePlatformSettings
from sourcetrace_platform.db import get_connection
from sourcetrace_platform.http import RateLimitedClient
from sourcetrace_platform.logging import configure_logging
from sourcetrace_platform.migrations import apply_all
from sourcetrace_platform.runs import RunContext, track_run


def test_contract_schema_migrations_table_structure(clean_platform_db: str) -> None:
    settings = BasePlatformSettings(env="ci", database_url=SecretStr(clean_platform_db))
    with get_connection("platform", settings=settings) as conn:
        cols = conn.execute(
            """
            SELECT column_name, data_type, character_maximum_length, is_nullable
            FROM information_schema.columns
            WHERE table_schema = 'platform' AND table_name = 'schema_migrations'
            ORDER BY ordinal_position
            """
        ).fetchall()

        assert cols == [
            ("filename", "text", None, "NO"),
            ("checksum_sha256", "character", 64, "NO"),
            ("applied_at", "timestamp with time zone", None, "NO"),
        ]

        pk_cols = conn.execute(
            """
            SELECT kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
             AND tc.table_schema = kcu.table_schema
            WHERE tc.table_schema = 'platform'
              AND tc.table_name = 'schema_migrations'
              AND tc.constraint_type = 'PRIMARY KEY'
            ORDER BY kcu.ordinal_position
            """
        ).fetchall()
        assert pk_cols == [("filename",)]


def test_contract_pipeline_runs_table_and_run_status_check(clean_platform_db: str) -> None:
    settings = BasePlatformSettings(env="ci", database_url=SecretStr(clean_platform_db))
    with get_connection("platform", settings=settings) as conn:
        cols = conn.execute(
            """
            SELECT column_name, data_type, is_nullable
            FROM information_schema.columns
            WHERE table_schema = 'platform' AND table_name = 'pipeline_runs'
            ORDER BY ordinal_position
            """
        ).fetchall()

        assert cols == [
            ("run_id", "uuid", "NO"),
            ("service_name", "text", "NO"),
            ("status", "text", "NO"),
            ("started_at", "timestamp with time zone", "NO"),
            ("finished_at", "timestamp with time zone", "YES"),
            ("git_sha", "text", "YES"),
            ("trigger", "text", "NO"),
            ("metrics_json", "jsonb", "NO"),
            ("error_summary", "text", "YES"),
        ]

        pk_cols = conn.execute(
            """
            SELECT kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
             AND tc.table_schema = kcu.table_schema
            WHERE tc.table_schema = 'platform'
              AND tc.table_name = 'pipeline_runs'
              AND tc.constraint_type = 'PRIMARY KEY'
            ORDER BY kcu.ordinal_position
            """
        ).fetchall()
        assert pk_cols == [("run_id",)]

        idx = conn.execute(
            """
            SELECT indexname
            FROM pg_indexes
            WHERE schemaname = 'platform'
              AND tablename = 'pipeline_runs'
              AND indexname = 'idx_pipeline_runs_service_started'
            """
        ).fetchone()
        assert idx == ("idx_pipeline_runs_service_started",)

        # RunStatus = Literal["running", "completed", "partial", "failed"]
        for valid_status in ("running", "completed", "partial", "failed"):
            conn.execute(
                "INSERT INTO platform.pipeline_runs (run_id, service_name, status) "
                "VALUES (%s, 'contract_test', %s)",
                (uuid4(), valid_status),
            )
        conn.commit()

        for invalid_status in ("pending", "success", "cancelled", ""):
            with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
                conn.execute(
                    "INSERT INTO platform.pipeline_runs (run_id, service_name, status) "
                    "VALUES (%s, 'contract_test', %s)",
                    (uuid4(), invalid_status),
                )


def test_contract_base_platform_settings_fields_and_config() -> None:
    assert issubclass(BasePlatformSettings, BaseSettings)
    assert BasePlatformSettings.model_config.get("env_file") == ".env"
    assert BasePlatformSettings.model_config.get("extra") == "ignore"

    fields = BasePlatformSettings.model_fields
    assert set(fields.keys()) == {"env", "database_url", "data_dir", "log_level"}
    assert fields["database_url"].is_required()
    assert fields["database_url"].annotation is SecretStr
    assert fields["env"].default == "local"
    assert get_origin(fields["env"].annotation) is Literal
    assert set(get_args(fields["env"].annotation)) == {"local", "ci", "prod"}
    assert fields["data_dir"].default == Path("./data")
    assert fields["log_level"].default == "INFO"

    class _ServiceSettings(BasePlatformSettings):
        service_secret: SecretStr | None = None

    assert _ServiceSettings.model_config.get("env_file") == ".env"
    assert "service_secret" in _ServiceSettings.model_fields


def test_contract_rate_limited_client_signature() -> None:
    init_sig = inspect.signature(RateLimitedClient.__init__)
    params = list(init_sig.parameters.values())
    param_names = [p.name for p in params]
    assert param_names[:5] == ["self", "max_rps", "max_per_5min", "headers", "auth"]
    assert params[4].default is None

    get_sig = inspect.signature(RateLimitedClient.get)
    get_params = list(get_sig.parameters.values())
    assert [p.name for p in get_params[:2]] == ["self", "url"]
    assert get_sig.return_annotation is httpx.Response

    with RateLimitedClient(
        5.0, 100, {"User-Agent": "SourceTrace test@example.com"}, None
    ) as client:
        assert isinstance(client, RateLimitedClient)


def test_contract_public_platform_interface_and_cli_subcommands() -> None:
    for symbol in (
        "BasePlatformSettings",
        "configure_logging",
        "get_connection",
        "apply_all",
        "track_run",
        "RateLimitedClient",
        "MigrationChecksumError",
        "NEON_WARN_STORAGE_MB",
        "RunStatus",
        "get_neon_storage_mb",
        "is_neon_storage_warning",
        "close_pools",
        "REDACTED",
        "redact_secrets",
    ):
        assert hasattr(sourcetrace_platform, symbol)

    cfg_params = list(inspect.signature(configure_logging).parameters.values())
    assert [p.name for p in cfg_params[:2]] == ["service_name", "settings"]

    conn_params = list(inspect.signature(get_connection).parameters.values())
    assert conn_params[0].name == "service_name"

    apply_params = list(inspect.signature(apply_all).parameters.values())
    assert apply_params[0].name == "conn"

    run_params = list(inspect.signature(track_run).parameters.values())
    assert [p.name for p in run_params[:2]] == ["service_name", "trigger"]
    assert run_params[1].default == "cli"
    assert hasattr(RunContext, "set_metric")
    assert hasattr(RunContext, "increment_metric")
    assert hasattr(RunContext, "mark_partial")

    parser = build_parser()
    parsed_migrate = parser.parse_args(["migrate"])
    assert parsed_migrate.command == "migrate"
    parsed_storage = parser.parse_args(["storage-check"])
    assert parsed_storage.command == "storage-check"

    ret: Any = inspect.signature(apply_all).return_annotation
    assert ret == list[str]
