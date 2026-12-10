import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date

from registry_sync.config import RegistrySyncSettings
from registry_sync.models import RegistrySyncError, SyncSummary
from registry_sync.runner import run_sync
from registry_sync.sources import SOURCE_REGISTRY
from sourcetrace_platform.config import collect_secret_values
from sourcetrace_platform.logging import configure_logging, redact_secrets
from sourcetrace_platform.runs import track_run


def _parse_iso_date(raw: str) -> date:
    try:
        return date.fromisoformat(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid YYYY-MM-DD date: {raw!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for python -m registry_sync."""
    parser = argparse.ArgumentParser(
        prog="python -m registry_sync",
        description="SourceTrace registry-sync CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sync_parser = subparsers.add_parser(
        "sync",
        help="Sync SEC EDGAR companyfacts and UK Companies House reference data",
    )
    sync_parser.add_argument(
        "--source",
        choices=["all", *SOURCE_REGISTRY],
        default="all",
        help="Target registry source to sync",
    )
    sync_parser.add_argument(
        "--since",
        type=_parse_iso_date,
        default=None,
        help="Only persist SEC EDGAR facts filed on or after YYYY-MM-DD",
    )
    sync_parser.add_argument(
        "--cik",
        action="append",
        default=[],
        help="Optional SEC CIK to sync instead of the full watchlist (repeatable)",
    )
    sync_parser.add_argument(
        "--company-number",
        action="append",
        default=[],
        help=(
            "Optional UK Companies House number to sync instead of the full watchlist (repeatable)"
        ),
    )
    sync_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and validate payloads without writing to registry_sync tables",
    )
    sync_parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero unless the sync finishes with status 'completed'",
    )
    return parser


def _execute_sync(args: argparse.Namespace, settings: RegistrySyncSettings) -> int:
    secrets = collect_secret_values(settings)
    summary: SyncSummary | None = None
    try:
        with track_run("registry_sync", trigger="cli", settings=settings) as run_ctx:
            summary = run_sync(
                source=args.source,
                since=args.since,
                ciks=args.cik,
                company_numbers=args.company_number,
                dry_run=args.dry_run,
                settings=settings,
                run_id=run_ctx.run_id,
            )
            run_ctx.set_metric("source", summary.source)
            run_ctx.set_metric("dry_run", bool(args.dry_run))
            run_ctx.set_metric("entities_requested", summary.entities_requested)
            run_ctx.set_metric("entities_succeeded", summary.entities_succeeded)
            run_ctx.set_metric("entities_skipped_unchanged", summary.entities_skipped_unchanged)
            run_ctx.set_metric("entities_failed", summary.entities_failed)
            run_ctx.set_metric("facts_upserted", summary.facts_upserted)
            run_ctx.set_metric("requests_made", summary.requests_made)
            run_ctx.set_metric("rate_limit_429_count", summary.rate_limit_429_count)
            run_ctx.set_metric("duration_ms", summary.duration_ms)

            if summary.status == "failed":
                raise RegistrySyncError(
                    summary.error_summary or "All requested registry-sync entities failed"
                )
            if summary.status == "partial":
                run_ctx.mark_partial()
    except (RegistrySyncError, ValueError) as exc:
        scrubbed = redact_secrets(str(exc), secrets)
        print(json.dumps({"error": type(exc).__name__, "detail": scrubbed}), file=sys.stderr)
        return 1

    assert summary is not None
    payload = {
        "run_id": str(summary.run_id),
        "source": summary.source,
        "status": summary.status,
        "dry_run": bool(args.dry_run),
        "entities_requested": summary.entities_requested,
        "entities_succeeded": summary.entities_succeeded,
        "entities_skipped_unchanged": summary.entities_skipped_unchanged,
        "entities_failed": summary.entities_failed,
        "facts_upserted": summary.facts_upserted,
        "requests_made": summary.requests_made,
        "rate_limit_429_count": summary.rate_limit_429_count,
        "duration_ms": summary.duration_ms,
        "error_summary": summary.error_summary,
    }
    print(json.dumps(payload, indent=2))
    if args.strict and summary.status != "completed":
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for python -m registry_sync."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    settings = RegistrySyncSettings()
    configure_logging("registry_sync", settings)

    if args.command == "sync":
        return _execute_sync(args, settings)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
