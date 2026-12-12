from pathlib import Path
from urllib.parse import urlsplit

import psycopg
import pytest
from pydantic import SecretStr

from sourcetrace_platform.config import BasePlatformSettings
from sourcetrace_platform.db import get_connection
from sourcetrace_platform.migrations import (
    MigrationChecksumError,
    apply_all,
    default_migrations_dir,
)


def test_database_url_is_isolated_for_tests(test_database_url: str) -> None:
    db_name = urlsplit(test_database_url).path.lstrip("/")
    assert db_name.endswith("_test")
    assert db_name not in {"", "postgres", "template0", "template1", "sourcetrace_platform"}


def test_migrations_idempotent_and_checksum_verified(
    test_database_url: str,
    tmp_path: Path,
) -> None:
    settings = BasePlatformSettings(env="ci", database_url=SecretStr(test_database_url))
    init_sql = (default_migrations_dir() / "0001_platform_init.sql").read_text(encoding="utf-8")
    (tmp_path / "0001_platform_init.sql").write_text(init_sql, encoding="utf-8")
    (tmp_path / "0002_test_table.sql").write_text(
        "CREATE TABLE IF NOT EXISTS platform.test_items (id INT PRIMARY KEY);",
        encoding="utf-8",
    )

    with get_connection("platform", settings=settings) as conn:
        conn.execute("DROP SCHEMA IF EXISTS platform CASCADE")
        conn.commit()

        applied_first = apply_all(conn, migrations_dir=tmp_path)
        assert applied_first == ["0001_platform_init.sql", "0002_test_table.sql"]

        applied_second = apply_all(conn, migrations_dir=tmp_path)
        assert applied_second == []

        (tmp_path / "0002_test_table.sql").write_text(
            "CREATE TABLE IF NOT EXISTS platform.test_items (id BIGINT PRIMARY KEY);",
            encoding="utf-8",
        )
        with pytest.raises(MigrationChecksumError, match=r"0002_test_table\.sql"):
            apply_all(conn, migrations_dir=tmp_path)


def test_migrations_nonexistent_dir_raises_file_not_found(
    clean_platform_db: str,
    tmp_path: Path,
) -> None:
    settings = BasePlatformSettings(env="ci", database_url=SecretStr(clean_platform_db))
    missing_dir = tmp_path / "missing_migrations_dir"
    with (
        get_connection("platform", settings=settings) as conn,
        pytest.raises(FileNotFoundError, match="Migrations directory not found"),
    ):
        apply_all(conn, migrations_dir=missing_dir)


def test_migrations_prevalidates_all_checksums_before_executing_unapplied(
    test_database_url: str,
    tmp_path: Path,
) -> None:
    settings = BasePlatformSettings(env="ci", database_url=SecretStr(test_database_url))
    init_sql = (default_migrations_dir() / "0001_platform_init.sql").read_text(encoding="utf-8")
    (tmp_path / "0001_platform_init.sql").write_text(init_sql, encoding="utf-8")
    (tmp_path / "0003_existing.sql").write_text(
        "CREATE TABLE IF NOT EXISTS platform.existing_table (id INT PRIMARY KEY);",
        encoding="utf-8",
    )

    with get_connection("platform", settings=settings) as conn:
        conn.execute("DROP SCHEMA IF EXISTS platform CASCADE")
        conn.commit()

        assert apply_all(conn, migrations_dir=tmp_path) == [
            "0001_platform_init.sql",
            "0003_existing.sql",
        ]

        (tmp_path / "0002_earlier_unapplied.sql").write_text(
            "CREATE TABLE IF NOT EXISTS platform.should_not_exist (id INT PRIMARY KEY);",
            encoding="utf-8",
        )
        (tmp_path / "0003_existing.sql").write_text(
            "CREATE TABLE IF NOT EXISTS platform.existing_table (id BIGINT PRIMARY KEY);",
            encoding="utf-8",
        )

        with pytest.raises(MigrationChecksumError, match=r"0003_existing\.sql"):
            apply_all(conn, migrations_dir=tmp_path)

        created = conn.execute("SELECT to_regclass('platform.should_not_exist')").fetchone()
        assert created == (None,)
        recorded = conn.execute(
            "SELECT filename FROM platform.schema_migrations ORDER BY filename"
        ).fetchall()
        assert recorded == [("0001_platform_init.sql",), ("0003_existing.sql",)]


def test_migrations_sql_syntax_error_rolls_back_cleanly(
    test_database_url: str,
    tmp_path: Path,
) -> None:
    settings = BasePlatformSettings(env="ci", database_url=SecretStr(test_database_url))
    init_sql = (default_migrations_dir() / "0001_platform_init.sql").read_text(encoding="utf-8")
    (tmp_path / "0001_platform_init.sql").write_text(init_sql, encoding="utf-8")
    (tmp_path / "0002_broken.sql").write_text(
        "CREATE TABLE platform.should_rollback (id INT PRIMARY KEY);\nCREAT TABL broken_syntax (;",
        encoding="utf-8",
    )

    with get_connection("platform", settings=settings) as conn:
        conn.execute("DROP SCHEMA IF EXISTS platform CASCADE")
        conn.commit()

        with pytest.raises(psycopg.errors.SyntaxError):
            apply_all(conn, migrations_dir=tmp_path)

        partial_table = conn.execute("SELECT to_regclass('platform.should_rollback')").fetchone()
        assert partial_table == (None,)

        recorded = conn.execute(
            "SELECT filename FROM platform.schema_migrations ORDER BY filename"
        ).fetchall()
        assert recorded == [("0001_platform_init.sql",)]


def test_migrations_empty_sql_file_recorded_and_idempotent(
    test_database_url: str,
    tmp_path: Path,
) -> None:
    settings = BasePlatformSettings(env="ci", database_url=SecretStr(test_database_url))
    init_sql = (default_migrations_dir() / "0001_platform_init.sql").read_text(encoding="utf-8")
    (tmp_path / "0001_platform_init.sql").write_text(init_sql, encoding="utf-8")
    (tmp_path / "0002_empty.sql").write_text("   \n\t\n", encoding="utf-8")

    with get_connection("platform", settings=settings) as conn:
        conn.execute("DROP SCHEMA IF EXISTS platform CASCADE")
        conn.commit()

        assert apply_all(conn, migrations_dir=tmp_path) == [
            "0001_platform_init.sql",
            "0002_empty.sql",
        ]
        assert apply_all(conn, migrations_dir=tmp_path) == []


def test_migrations_corrupted_utf8_bytes_fails_without_recording(
    test_database_url: str,
    tmp_path: Path,
) -> None:
    settings = BasePlatformSettings(env="ci", database_url=SecretStr(test_database_url))
    init_sql = (default_migrations_dir() / "0001_platform_init.sql").read_text(encoding="utf-8")
    (tmp_path / "0001_platform_init.sql").write_text(init_sql, encoding="utf-8")
    (tmp_path / "0002_corrupt.sql").write_bytes(b"\xff\xfe\x00SELECT 1;")

    with get_connection("platform", settings=settings) as conn:
        conn.execute("DROP SCHEMA IF EXISTS platform CASCADE")
        conn.commit()

        with pytest.raises(UnicodeDecodeError):
            apply_all(conn, migrations_dir=tmp_path)

        recorded = conn.execute(
            "SELECT filename FROM platform.schema_migrations ORDER BY filename"
        ).fetchall()
        assert recorded == [("0001_platform_init.sql",)]
