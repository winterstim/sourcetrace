import argparse
import json
import sys
from collections.abc import Sequence

import gspread
import psycopg

from report.build import build_report
from report.config import ReportSettings
from report.gates import GateError
from report.sheets import SheetsConfigError
from report.targets import TARGET_CHOICES
from sourcetrace_platform.logging import configure_logging


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m report")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="Build the proof site, workbook and Google Sheet")
    build.add_argument(
        "--target",
        choices=TARGET_CHOICES,
        default="all",
        help="Which output to build",
    )
    build.add_argument(
        "--skip-sheets",
        action="store_true",
        help="Do not call Google Sheets (offline runs)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for python -m report."""
    args = _build_parser().parse_args(argv)
    settings = ReportSettings()
    configure_logging("report", settings)
    try:
        result = build_report(settings, target=args.target, skip_sheets=args.skip_sheets)
    except GateError as exc:
        failures = [{"gate": f.gate, "detail": f.detail} for f in exc.failures]
        print(
            json.dumps({"status": "failed", "gate_failures": failures}, indent=2), file=sys.stderr
        )
        return 1
    except gspread.exceptions.APIError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        print(
            json.dumps(
                {
                    "status": "failed",
                    "error": "GoogleSheetsApiError",
                    "detail": "Google Sheets rejected the request"
                    + (f" (HTTP {status})" if status else ""),
                }
            ),
            file=sys.stderr,
        )
        return 1
    except (SheetsConfigError, psycopg.Error, OSError) as exc:
        print(json.dumps({"status": "failed", "error": type(exc).__name__}), file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "status": "published",
                "publish_key": result.publish_key,
                "bundle_bytes": result.bundle_bytes,
                "targets": result.targets,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
