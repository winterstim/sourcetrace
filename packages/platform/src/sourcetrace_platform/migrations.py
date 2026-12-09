import hashlib
from pathlib import Path
from typing import Any

import psycopg


class MigrationChecksumError(RuntimeError):
    """Raised when an already-applied migration file has changed on disk."""


def default_migrations_dir() -> Path:
    """Locate the repo-root migrations directory."""
    candidate = Path(__file__).resolve().parents[4] / "migrations"
    if candidate.is_dir():
        return candidate
    return Path.cwd() / "migrations"


def _load_applied_migrations(conn: psycopg.Connection[Any]) -> dict[str, str]:
    exists_row = conn.execute(
        "SELECT to_regclass('platform.schema_migrations') IS NOT NULL"
    ).fetchone()
    if exists_row is None or not exists_row[0]:
        return {}
    rows = conn.execute(
        "SELECT filename, checksum_sha256 FROM platform.schema_migrations"
    ).fetchall()
    return {str(row[0]): str(row[1]) for row in rows}


def apply_all(
    conn: psycopg.Connection[Any],
    migrations_dir: Path | None = None,
) -> list[str]:
    """Apply unapplied numbered SQL migrations in sorted filename order with SHA-256 checks."""
    target_dir = migrations_dir if migrations_dir is not None else default_migrations_dir()
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Migrations directory not found: {target_dir}")

    sql_files = sorted(target_dir.glob("*.sql"), key=lambda path: path.name)
    applied_map = _load_applied_migrations(conn)
    if not conn.autocommit:
        conn.commit()

    candidates: list[tuple[Path, bytes, str]] = []
    for sql_file in sql_files:
        raw_bytes = sql_file.read_bytes()
        checksum = hashlib.sha256(raw_bytes).hexdigest()
        existing_checksum = applied_map.get(sql_file.name)
        if existing_checksum is not None:
            if existing_checksum != checksum:
                raise MigrationChecksumError(
                    f"Checksum mismatch for {sql_file.name}: "
                    f"expected {existing_checksum}, got {checksum}"
                )
            continue
        candidates.append((sql_file, raw_bytes, checksum))

    newly_applied: list[str] = []
    for sql_file, raw_bytes, checksum in candidates:
        sql_text = raw_bytes.decode("utf-8")
        with conn.transaction():
            if sql_text.strip():
                conn.execute(sql_text)
            conn.execute(
                "INSERT INTO platform.schema_migrations (filename, checksum_sha256) "
                "VALUES (%s, %s)",
                (sql_file.name, checksum),
            )
        newly_applied.append(sql_file.name)

    return newly_applied
