import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ingest_docs.runner import run_ingest
from ingest_docs.sources import cli_source_choices
from ingest_docs.watchlist import load_watchlist_ciks


def _parse_ciks(raw_ciks: Sequence[str]) -> tuple[str, ...]:
    parsed: list[str] = []
    for entry in raw_ciks:
        for part in entry.split(","):
            cleaned = part.strip()
            if cleaned:
                parsed.append(cleaned)
    return tuple(parsed)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ingest_docs")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run document ingestion")
    run_parser.add_argument(
        "--source",
        choices=cli_source_choices(),
        default="all",
        help="Document source to ingest",
    )
    run_parser.add_argument("--seed", type=int, default=42, help="Deterministic synthetic seed")
    run_parser.add_argument(
        "--ciks",
        nargs="*",
        default=(),
        help="SEC CIK identifiers (space or comma separated)",
    )
    run_parser.add_argument(
        "--watchlist",
        type=Path,
        default=None,
        help="Registry watchlist YAML; its sec_edgar entities are added to the CIK list",
    )
    run_parser.add_argument(
        "--synthetic-count",
        type=int,
        default=5,
        help="Number of synthetic invoices to generate",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and build manifest in memory without writing files or Postgres rows",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ingest-docs."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        ciks = _parse_ciks(args.ciks)
        if args.watchlist is not None:
            try:
                watchlist_ciks = load_watchlist_ciks(args.watchlist)
            except (OSError, ValueError) as exc:
                parser.error(f"cannot read watchlist: {exc}")
            ciks = tuple(dict.fromkeys((*ciks, *watchlist_ciks)))
        result = run_ingest(
            args.source,
            seed=args.seed,
            ciks=ciks,
            synthetic_count=args.synthetic_count,
            dry_run=args.dry_run,
        )
        summary = {
            "run_id": str(result.run_id),
            "doc_source": result.doc_source,
            "status": result.status,
            "dry_run": result.dry_run,
            "docs_attempted": result.docs_attempted,
            "docs_ingested": result.docs_ingested,
            "docs_skipped_duplicate": result.docs_skipped_duplicate,
            "docs_failed": result.docs_failed,
            "edgar_requests_total": result.edgar_requests_total,
            "avg_req_per_sec": result.avg_req_per_sec,
            "run_duration_ms": result.run_duration_ms,
            "manifest_path": result.manifest_path,
            "latest_manifest_path": result.latest_manifest_path,
        }
        print(json.dumps(summary, indent=2))
        return 1 if result.status == "failed" else 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
