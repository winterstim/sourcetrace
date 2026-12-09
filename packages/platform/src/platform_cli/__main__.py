import argparse
from collections.abc import Sequence
from pathlib import Path

from sourcetrace_platform.config import BasePlatformSettings
from sourcetrace_platform.db import close_pools, get_connection
from sourcetrace_platform.logging import configure_logging
from sourcetrace_platform.migrations import apply_all
from sourcetrace_platform.runs import (
    NEON_WARN_STORAGE_MB,
    get_neon_storage_mb,
    is_neon_storage_warning,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for platform_cli."""
    parser = argparse.ArgumentParser(prog="platform_cli", description="SourceTrace platform CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    migrate_parser = subparsers.add_parser("migrate", help="Apply pending SQL migrations")
    migrate_parser.add_argument(
        "--migrations-dir",
        type=Path,
        default=None,
        help="Optional override path to migrations directory",
    )

    subparsers.add_parser("storage-check", help="Print current Postgres database size in MB")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run platform CLI commands."""
    parser = build_parser()
    args = parser.parse_args(argv)

    settings = BasePlatformSettings()  # type: ignore[call-arg]
    logger = configure_logging("platform", settings)

    try:
        if args.command == "migrate":
            with get_connection("platform", settings=settings) as conn:
                applied = apply_all(conn, migrations_dir=args.migrations_dir)
            logger.info("migrations_completed", applied_count=len(applied), applied=applied)
            print(f"Applied {len(applied)} migration(s): {', '.join(applied) or 'none'}")
            return 0

        if args.command == "storage-check":
            with get_connection("platform", settings=settings) as conn:
                storage_mb = get_neon_storage_mb(conn)
            if is_neon_storage_warning(storage_mb):
                logger.warning(
                    "neon_storage_warning",
                    neon_storage_mb=storage_mb,
                    threshold_mb=NEON_WARN_STORAGE_MB,
                )
            else:
                logger.info("neon_storage_ok", neon_storage_mb=storage_mb)
            print(f"Database storage: {storage_mb:.2f} MB")
            return 0
    finally:
        close_pools()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
