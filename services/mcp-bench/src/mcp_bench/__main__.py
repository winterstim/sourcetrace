import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import psycopg
from pydantic import TypeAdapter

from core_verify.models import VerifiedField
from llm_adapter import AdapterError
from mcp_bench.cli_runners import scrub_for_log
from mcp_bench.config import MCPBenchSettings
from mcp_bench.files import atomic_write_text, read_bounded_text
from mcp_bench.harness import HarnessError, list_drivers
from mcp_bench.manifest import ManifestError, load_manifest
from mcp_bench.models import BenchmarkSummary
from mcp_bench.runner import run_benchmark
from mcp_bench.scorer import score_verified_submissions, write_benchmark_artifacts
from mcp_bench.server import BenchSession, run_stdio_server
from mcp_bench.store import load_benchmark_summary
from sourcetrace_platform.logging import configure_logging

_SUBMISSIONS_ADAPTER = TypeAdapter(dict[str, list[VerifiedField]])


def _parse_csv_items(raw_items: Sequence[str]) -> list[str]:
    parsed: list[str] = []
    for entry in raw_items:
        for part in entry.split(","):
            cleaned = part.strip()
            if cleaned:
                parsed.append(cleaned)
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mcp_bench",
        description="SourceTrace mcp-bench server and benchmark harness CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the local stdio MCP server for benchmark document tools",
    )
    serve_parser.add_argument("--manifest", type=Path, default=None, help="Path to manifest.json")
    serve_parser.add_argument(
        "--doc-id",
        default=None,
        help="Restrict MCP session access to a single doc_id",
    )
    serve_parser.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="Optional atomic JSON state file for tool call and verification tracking",
    )
    serve_parser.add_argument(
        "--render-png-dir",
        type=Path,
        default=None,
        help="Optional directory for rendered 150 DPI page PNGs",
    )
    serve_parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory for cached parsed document JSON",
    )
    serve_parser.add_argument(
        "--max-refusals",
        type=int,
        default=None,
        help="Maximum submission refusals before terminating with refused_limit_reached",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Run extraction benchmark runners against a golden manifest",
    )
    run_parser.add_argument("--manifest", type=Path, default=None, help="Path to manifest.json")
    run_parser.add_argument(
        "--runners",
        nargs="+",
        default=list(list_drivers()),
        help="Runners to execute (e.g. claude codex gemini muse)",
    )
    run_parser.add_argument(
        "--doc-ids",
        nargs="*",
        default=(),
        help="Optional subset of doc_ids to benchmark",
    )
    run_parser.add_argument("--model", default=None, help="Optional model ID override")
    run_parser.add_argument("--repeats", type=int, default=1, help="Number of repeats per runner")
    run_parser.add_argument(
        "--timeout-s",
        type=float,
        default=None,
        help="Per-document CLI subprocess timeout in seconds",
    )
    run_parser.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministic offline fixture mode without external CLI/API calls",
    )
    run_parser.add_argument(
        "--no-db",
        action="store_true",
        help="Skip Postgres persistence even when DATABASE_URL is configured",
    )
    run_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for benchmark_summary.json and benchmark_comparison.md",
    )

    score_parser = subparsers.add_parser(
        "score",
        help="Deterministically score verified submissions JSON against a manifest",
    )
    score_parser.add_argument("--manifest", type=Path, required=True, help="Path to manifest.json")
    score_parser.add_argument(
        "--submissions",
        type=Path,
        required=True,
        help="Path to JSON mapping doc_id to list[VerifiedField]",
    )
    score_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path for JSON score report",
    )

    report_parser = subparsers.add_parser(
        "report",
        help="Generate benchmark_summary.json and benchmark_comparison.md from DB or JSON",
    )
    report_parser.add_argument("--manifest", type=Path, default=None, help="Path to manifest.json")
    report_parser.add_argument(
        "--golden-set-id",
        default=None,
        help="Optional golden_set_id filter when reading from Postgres",
    )
    report_parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Existing benchmark_summary.json to re-render without DB access",
    )
    report_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for comparison artifacts",
    )
    return parser


def _cmd_serve(args: argparse.Namespace, settings: MCPBenchSettings) -> int:
    manifest_path = args.manifest if args.manifest is not None else settings.default_manifest_path
    loaded = load_manifest(manifest_path)
    allowed = frozenset({args.doc_id}) if args.doc_id else None
    max_refusals = args.max_refusals if args.max_refusals is not None else settings.max_refusals
    cache_dir = (
        args.cache_dir if args.cache_dir is not None else settings.data_dir / "extract" / "pages"
    )
    session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=allowed,
        render_png_dir=args.render_png_dir,
        cache_dir=cache_dir,
        max_refusals=max_refusals,
        state_file=args.state_file,
    )
    run_stdio_server(session)
    return 0


def _cmd_run(args: argparse.Namespace, settings: MCPBenchSettings) -> int:
    effective_settings = (
        settings.model_copy(update={"cli_timeout_s": args.timeout_s})
        if args.timeout_s is not None
        else settings
    )
    runners = _parse_csv_items(args.runners)
    doc_ids = _parse_csv_items(args.doc_ids) if args.doc_ids else None
    summary = run_benchmark(
        args.manifest,
        runners=runners,
        doc_ids=doc_ids,
        model_override=args.model,
        repeats=args.repeats,
        offline=args.offline,
        persist_db=False if args.no_db else None,
        output_dir=args.output_dir,
        settings=effective_settings,
        trigger="cli",
    )
    print(summary.model_dump_json(indent=2))
    return 0 if any(row.status != "failed" for row in summary.runners) else 1


def _cmd_score(args: argparse.Namespace) -> int:
    loaded = load_manifest(args.manifest)
    raw_submissions = json.loads(read_bounded_text(args.submissions))
    submissions = _SUBMISSIONS_ADAPTER.validate_python(raw_submissions)
    scores = score_verified_submissions(loaded.manifest.documents, submissions)
    payload = json.dumps([s.model_dump(mode="json") for s in scores], indent=2)
    if args.output is not None:
        atomic_write_text(args.output, payload + "\n")
    print(payload)
    return 0


def _cmd_report(args: argparse.Namespace, settings: MCPBenchSettings) -> int:
    output_dir = args.output_dir if args.output_dir is not None else settings.artifacts_dir
    if args.summary is not None:
        summary = BenchmarkSummary.model_validate_json(read_bounded_text(args.summary))
    else:
        loaded = load_manifest(args.manifest) if args.manifest is not None else None
        summary = load_benchmark_summary(
            settings,
            loaded_manifest=loaded,
            golden_set_id=args.golden_set_id,
        )
    json_path, md_path = write_benchmark_artifacts(summary, output_dir)
    print(json.dumps({"summary_json": str(json_path), "comparison_md": str(md_path)}, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for python -m mcp_bench."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    settings = MCPBenchSettings()
    configure_logging("mcp_bench", settings)

    try:
        if args.command == "serve":
            return _cmd_serve(args, settings)
        if args.command == "run":
            return _cmd_run(args, settings)
        if args.command == "score":
            return _cmd_score(args)
        if args.command == "report":
            return _cmd_report(args, settings)
    except (HarnessError, ManifestError, AdapterError, psycopg.Error, ValueError, OSError) as exc:
        detail = scrub_for_log(str(exc), settings)
        print(json.dumps({"error": type(exc).__name__, "detail": detail}), file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
