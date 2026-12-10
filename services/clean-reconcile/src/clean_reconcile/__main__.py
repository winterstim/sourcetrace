import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from clean_reconcile.config import CleanReconcileSettings
from clean_reconcile.loader import ConservationProofError
from clean_reconcile.runner import run_reconcile
from clean_reconcile.stager import StagingError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m clean_reconcile")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Stage, validate, reconcile, and load tabular data",
    )
    run_parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to CSV, JSON array, or JSONL input file",
    )
    run_parser.add_argument(
        "--format",
        dest="source_format",
        required=True,
        choices=("csv", "json"),
        help="Input file format",
    )
    run_parser.add_argument(
        "--schema",
        dest="schema_name",
        default=None,
        help="Registered reconciliation schema name (default: company_ledger)",
    )
    run_parser.add_argument(
        "--locale",
        default=None,
        help="Locale hint for ambiguous numeric dates (e.g. en_GB or en_US)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for clean-reconcile."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        settings = CleanReconcileSettings()
        try:
            result = run_reconcile(
                args.input,
                args.source_format,
                settings=settings,
                schema_name=args.schema_name,
                locale_hint=args.locale,
                trigger="cli",
            )
        except (FileNotFoundError, StagingError, ConservationProofError, ValueError) as exc:
            error_payload = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "detail": str(exc),
            }
            print(json.dumps(error_payload, indent=2), file=sys.stderr)
            return 1

        print(json.dumps(result.model_dump(mode="json"), indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
