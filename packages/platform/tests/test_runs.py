import io
import json
import subprocess
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from pydantic import SecretStr, ValidationError

from sourcetrace_platform import runs as runs_mod
from sourcetrace_platform.config import BasePlatformSettings
from sourcetrace_platform.db import get_connection
from sourcetrace_platform.logging import REDACTED, configure_logging
from sourcetrace_platform.runs import RunContext, get_neon_storage_mb, track_run


class _RunSettings(BasePlatformSettings):
    primary_api_key: SecretStr | None = None
    secondary_api_key: SecretStr | None = None


def test_track_run_records_running_completed_and_redacts_failed(
    clean_platform_db: str,
) -> None:
    fake_openai = "".join(("sk-", "runSecret", "123456"))
    fake_gemini = "".join(("AIza", "SyRunSecret", "98765"))
    settings = _RunSettings(
        env="ci",
        database_url=SecretStr(clean_platform_db),
        primary_api_key=SecretStr(fake_openai),
        secondary_api_key=SecretStr(fake_gemini),
    )

    with track_run("extract", trigger="pytest", settings=settings) as run:
        assert run.status == "running"
        run.set_metric("docs_processed", 3)
        run.increment_metric("docs_processed", 2)
        completed_id = run.run_id

        with get_connection("platform", settings=settings) as check_conn:
            in_flight = check_conn.execute(
                "SELECT service_name, status, finished_at, trigger "
                "FROM platform.pipeline_runs WHERE run_id = %s",
                (completed_id,),
            ).fetchone()
            assert in_flight is not None
            assert in_flight[0] == "extract"
            assert in_flight[1] == "running"
            assert in_flight[2] is None
            assert in_flight[3] == "pytest"

    assert run.status == "completed"

    with get_connection("platform", settings=settings) as conn:
        storage_mb = get_neon_storage_mb(conn)
        assert storage_mb > 0.0
        row = conn.execute(
            "SELECT status, finished_at, metrics_json, error_summary "
            "FROM platform.pipeline_runs WHERE run_id = %s",
            (completed_id,),
        ).fetchone()
        assert row is not None
        assert row[0] == "completed"
        assert row[1] is not None
        assert row[2]["docs_processed"] == 5
        assert "duration_ms" in row[2]
        assert "neon_storage_mb" in row[2]
        assert row[3] is None

    failed_id = None
    pem_label = " ".join(("RSA", "PRIVATE", "KEY"))
    pem_block = f"-----BEGIN {pem_label}-----\nSECRETKEYDATA\n-----END {pem_label}-----"
    long_tail = "x" * 2500
    with (
        pytest.raises(RuntimeError, match="boom"),
        track_run("extract", trigger="pytest", settings=settings) as run,
    ):
        failed_id = run.run_id
        raise RuntimeError(
            f"boom connecting to {clean_platform_db} with key {fake_openai} "
            f"google={fake_gemini} Bearer bearertok123 {pem_block} {long_tail}"
        )

    assert failed_id is not None
    assert run.status == "failed"

    with get_connection("platform", settings=settings) as conn:
        row = conn.execute(
            "SELECT status, finished_at, metrics_json, error_summary "
            "FROM platform.pipeline_runs WHERE run_id = %s",
            (failed_id,),
        ).fetchone()
        assert row is not None
        assert row[0] == "failed"
        assert row[1] is not None
        assert "duration_ms" in row[2]
        summary = row[3]
        assert summary is not None
        assert len(summary) <= 2000
        assert fake_openai not in summary
        assert fake_gemini not in summary
        assert "bearertok123" not in summary
        assert "SECRETKEYDATA" not in summary
        assert REDACTED in summary


def test_track_run_mark_partial_persists_partial_status(clean_platform_db: str) -> None:
    settings = BasePlatformSettings(env="ci", database_url=SecretStr(clean_platform_db))

    with track_run("extract", trigger="pytest", settings=settings) as run:
        assert run.status == "running"
        run.set_metric("failed_docs", 1)
        run.mark_partial()
        partial_id = run.run_id

    assert run.status == "partial"

    with get_connection("platform", settings=settings) as conn:
        row = conn.execute(
            "SELECT status, finished_at, metrics_json, error_summary "
            "FROM platform.pipeline_runs WHERE run_id = %s",
            (partial_id,),
        ).fetchone()
        assert row is not None
        assert row[0] == "partial"
        assert row[1] is not None
        assert row[2]["failed_docs"] == 1
        assert row[3] is None


def test_run_context_metric_helpers_and_dsn_secret_extraction() -> None:
    ctx = RunContext(
        run_id=uuid4(),
        service_name="extract",
        trigger="cli",
        started_at=datetime.now(UTC),
    )
    ctx.set_metric("flag", True)
    ctx.increment_metric("flag", 3)
    assert ctx.metrics["flag"] == 3

    ctx.increment_metric("rows", 4)
    ctx.increment_metric("rows", 2.5)
    assert ctx.metrics["rows"] == 6.5

    secrets = runs_mod._secrets_for_redaction(
        None,
        "postgres://appuser:bare_dsn%40pw@localhost:5432/db",
    )
    assert "postgres://appuser:bare_dsn%40pw@localhost:5432/db" in secrets
    assert "bare_dsn%40pw" in secrets
    assert "bare_dsn@pw" in secrets


def test_resolve_git_sha_env_and_subprocess_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_SHA", "abcdef1234567890")
    assert runs_mod._resolve_git_sha() == "abcdef123456"

    monkeypatch.delenv("GITHUB_SHA", raising=False)

    def raise_oserror(*_args: object, **_kwargs: object) -> object:
        raise OSError("git missing")

    monkeypatch.setattr(runs_mod.subprocess, "run", raise_oserror)
    assert runs_mod._resolve_git_sha() is None

    def return_nonzero(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["git"], returncode=128, stdout="", stderr="err")

    monkeypatch.setattr(runs_mod.subprocess, "run", return_nonzero)
    assert runs_mod._resolve_git_sha() is None


def test_track_run_emits_neon_storage_warning_when_over_threshold(
    clean_platform_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = io.StringIO()
    settings = BasePlatformSettings(
        env="ci",
        database_url=SecretStr(clean_platform_db),
    )
    configure_logging("platform", settings, stream=stream)
    monkeypatch.setattr(runs_mod, "get_neon_storage_mb", lambda _conn: 412.5)

    with track_run("report", trigger="schedule", settings=settings) as run:
        run_id = run.run_id

    output = stream.getvalue().strip()
    events = [json.loads(line) for line in output.splitlines() if line.strip()]
    assert any(
        ev.get("event") == "neon_storage_warning" and ev.get("neon_storage_mb") == 412.5
        for ev in events
    )

    assert run.status == "completed"

    with get_connection("platform", settings=settings) as conn:
        row = conn.execute(
            "SELECT status, metrics_json FROM platform.pipeline_runs WHERE run_id = %s",
            (run_id,),
        ).fetchone()
        assert row is not None
        assert row[0] == "completed"
        assert row[1]["neon_storage_mb"] == 412.5


def test_track_run_missing_database_url_raises_validation_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)

    with (
        pytest.raises(ValidationError, match="database_url"),
        track_run("extract"),
    ):
        pass


def test_track_run_preserves_original_exception_when_finish_update_fails(
    clean_platform_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = BasePlatformSettings(env="ci", database_url=SecretStr(clean_platform_db))
    warnings: list[tuple[str, dict[str, object]]] = []

    class SpyLogger:
        def warning(self, event: str, **kwargs: object) -> None:
            warnings.append((event, kwargs))

    def failing_finish(*_args: object, **_kwargs: object) -> None:
        raise psycopg.OperationalError("connection lost during failure update")

    orig_get_connection = runs_mod.get_connection
    calls = 0

    @contextmanager
    def flaky_get_connection(
        service_name: str,
        *,
        dsn: str | None = None,
        settings: BasePlatformSettings | None = None,
    ) -> Any:
        nonlocal calls
        calls += 1
        with orig_get_connection(service_name, dsn=dsn, settings=settings) as conn:
            yield conn

    monkeypatch.setattr(runs_mod, "_logger", SpyLogger())
    monkeypatch.setattr(runs_mod, "_finish_run", failing_finish)
    monkeypatch.setattr(runs_mod, "get_connection", flaky_get_connection)

    with (
        pytest.raises(ValueError, match="root failure"),
        track_run("extract", trigger="pytest", settings=settings),
    ):
        raise ValueError("root failure")

    assert calls == 2
    assert len(warnings) == 1
    assert warnings[0][0] == "pipeline_run_update_failed"
