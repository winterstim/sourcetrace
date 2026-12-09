import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import SecretStr

from platform_cli import __main__ as cli_mod
from platform_cli.__main__ import main
from sourcetrace_platform.config import BasePlatformSettings
from sourcetrace_platform.db import get_connection
from sourcetrace_platform.migrations import default_migrations_dir


def test_platform_cli_migrate_and_storage_check(
    clean_platform_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "ci")
    monkeypatch.setenv("DATABASE_URL", clean_platform_db)

    assert main(["migrate"]) == 0
    assert main(["storage-check"]) == 0


def test_platform_cli_migrate_custom_migrations_dir(
    test_database_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "ci")
    monkeypatch.setenv("DATABASE_URL", test_database_url)

    init_sql = (default_migrations_dir() / "0001_platform_init.sql").read_text(encoding="utf-8")
    (tmp_path / "0001_platform_init.sql").write_text(init_sql, encoding="utf-8")
    (tmp_path / "0002_cli_custom.sql").write_text(
        "CREATE TABLE IF NOT EXISTS platform.cli_custom_check (id INT PRIMARY KEY);",
        encoding="utf-8",
    )

    settings = BasePlatformSettings(env="ci", database_url=SecretStr(test_database_url))
    with get_connection("platform", settings=settings) as conn:
        conn.execute("DROP SCHEMA IF EXISTS platform CASCADE")
        conn.commit()

    assert main(["migrate", "--migrations-dir", str(tmp_path)]) == 0

    with get_connection("platform", settings=settings) as conn:
        row = conn.execute(
            "SELECT filename FROM platform.schema_migrations ORDER BY filename"
        ).fetchall()
        assert row == [("0001_platform_init.sql",), ("0002_cli_custom.sql",)]


def test_platform_cli_subprocess_migrate_and_storage_check(clean_platform_db: str) -> None:
    env = {
        "ENV": "ci",
        "DATABASE_URL": clean_platform_db,
        "PATH": os.environ.get("PATH", ""),
    }
    migrate_proc = subprocess.run(
        [sys.executable, "-m", "platform_cli", "migrate"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert migrate_proc.returncode == 0, migrate_proc.stderr
    assert "Applied" in migrate_proc.stdout

    storage_proc = subprocess.run(
        [sys.executable, "-m", "platform_cli", "storage-check"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert storage_proc.returncode == 0, storage_proc.stderr
    assert "Database storage:" in storage_proc.stdout
    assert "MB" in storage_proc.stdout


@pytest.mark.parametrize("argv", [[], ["unknown-command"]])
def test_platform_cli_invalid_subcommand_exits_nonzero(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(argv)
    assert exc_info.value.code != 0


def test_platform_cli_nonexistent_migrations_dir_closes_pools(
    clean_platform_db: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "ci")
    monkeypatch.setenv("DATABASE_URL", clean_platform_db)

    closed = False

    def spy_close_pools() -> None:
        nonlocal closed
        closed = True

    monkeypatch.setattr(cli_mod, "close_pools", spy_close_pools)

    with pytest.raises(FileNotFoundError):
        main(["migrate", "--migrations-dir", str(tmp_path / "missing_cli_migrations_dir")])

    assert closed is True


def test_platform_cli_storage_check_warns_above_threshold(
    clean_platform_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "ci")
    monkeypatch.setenv("DATABASE_URL", clean_platform_db)

    stream = io.StringIO()
    orig_configure = cli_mod.configure_logging

    def capture_configure(service_name: str, settings: BasePlatformSettings) -> object:
        return orig_configure(service_name, settings, stream=stream)

    monkeypatch.setattr(cli_mod, "configure_logging", capture_configure)
    monkeypatch.setattr(cli_mod, "get_neon_storage_mb", lambda _conn: 450.25)

    assert main(["storage-check"]) == 0
    events = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    assert any(
        ev.get("event") == "neon_storage_warning" and ev.get("neon_storage_mb") == 450.25
        for ev in events
    )
