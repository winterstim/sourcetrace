import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import get_args

from extract.doc_types import get_doc_type, list_doc_types
from extract.models import ExtractRunSummary, RevalidationSummary
from extract.runner import (
    get_extract_status,
    revalidate_verified,
    run_extract,
    verify_candidates_file,
)
from llm_adapter.config import ProviderName

_PROVIDER_CHOICES = tuple(get_args(ProviderName))

EXIT_FAILED = 1
EXIT_PARTIAL = 3


def run_exit_code(summary: ExtractRunSummary) -> int:
    """0 when every document finished, 1 when the run failed, 3 when some did not finish.

    Exit 3 means documents failed or the provider became unavailable: the run produced
    something, but not everything, and the caller must not treat it as green.
    """
    if summary.status == "failed":
        return EXIT_FAILED
    unavailable = any(outcome.provider_unavailable for outcome in summary.document_outcomes)
    if summary.docs_failed > 0 or unavailable:
        return EXIT_PARTIAL
    return 0


# Above this share of skipped values the warning says so; the run still passes.
_HIGH_SKIPPED_SHARE = 0.5


def revalidate_exit_code(summary: RevalidationSummary) -> int:
    """0 when stored values were rechecked, 3 when a document failed or nothing was checked.

    Sources that are gone are skipped; a high share of them only raises a warning, so a cache
    that could not be restored does not block the day's run.
    """
    if summary.docs_failed > 0:
        return EXIT_PARTIAL
    if summary.values_total > 0 and summary.docs_checked == 0:
        return EXIT_PARTIAL
    return 0


def revalidate_warnings(summary: RevalidationSummary) -> list[str]:
    """GitHub workflow commands that announce documents left unchecked."""
    if summary.docs_skipped == 0:
        return []
    high = (
        summary.values_total > 0
        and summary.values_skipped / summary.values_total > _HIGH_SKIPPED_SHARE
    )
    return [
        "::warning title=Stored values not rechecked::"
        f"{summary.docs_skipped} document(s) were skipped because their source file is gone; "
        f"{summary.values_skipped} stored value(s) of {summary.values_total} were not rechecked "
        "under the current rules."
        + (" More than half of the stored values were skipped." if high else "")
    ]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m extract")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run document extraction and verification")
    source_group = run_parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--latest",
        action="store_true",
        help="Read documents from DATA_DIR/ingest_docs/manifests/latest.manifest.json",
    )
    source_group.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Explicit path to an ingest-docs manifest JSON file",
    )
    source_group.add_argument(
        "--doc-id",
        dest="doc_ids",
        action="append",
        default=[],
        help="Specific 64-hex doc_id from ingest_docs.documents (repeatable)",
    )
    run_parser.add_argument(
        "--doc-type",
        default=None,
        help="Optional registered document type filter",
    )
    run_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of documents to process",
    )
    run_parser.add_argument(
        "--provider",
        choices=_PROVIDER_CHOICES,
        default=None,
        help="Override LLM provider",
    )
    run_parser.add_argument(
        "--model",
        default=None,
        help="Override LLM model identifier",
    )

    run_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract documents that already have a completed run for this schema and model",
    )

    verify_parser = subparsers.add_parser(
        "verify",
        help="Run deterministic verification for a candidate JSON file against a document",
    )
    verify_parser.add_argument("--file", type=Path, required=True, help="Path to source document")
    verify_parser.add_argument("--doc-id", required=True, help="64-hex document SHA-256")
    verify_parser.add_argument(
        "--candidates",
        type=Path,
        required=True,
        help="Path to JSON array of FieldCandidate objects",
    )
    verify_parser.add_argument(
        "--locale-hint",
        default=None,
        help="Optional locale hint (for example en_US or en_GB)",
    )

    revalidate_parser = subparsers.add_parser(
        "revalidate",
        help=(
            "Re-check stored verified values against the current guards without any model "
            "call; values that fail move to review"
        ),
    )
    revalidate_parser.add_argument(
        "--doc-id",
        dest="doc_ids",
        action="append",
        default=[],
        help="Only this 64-hex doc_id (repeatable)",
    )
    revalidate_parser.add_argument("--doc-type", default=None, help="Only this document type")
    revalidate_parser.add_argument(
        "--limit", type=int, default=None, help="Maximum number of documents to check"
    )
    revalidate_parser.add_argument(
        "--dry-run", action="store_true", help="Report what would be demoted; write nothing"
    )

    subparsers.add_parser("status", help="Show extraction counts and pending review summary")
    subparsers.add_parser("doc-types", help="List registered document type schemas")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the extract service."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        summary = run_extract(
            manifest_path=args.manifest,
            doc_ids=args.doc_ids,
            doc_type=args.doc_type,
            limit=args.limit,
            provider=args.provider,
            model=args.model,
            force=args.force,
        )
        payload = {
            "run_id": str(summary.run_id),
            "status": summary.status,
            "docs_attempted": summary.docs_attempted,
            "docs_succeeded": summary.docs_succeeded,
            "docs_partial": summary.docs_partial,
            "docs_failed": summary.docs_failed,
            "docs_skipped": summary.docs_skipped,
            "total_fields": summary.total_fields,
            "verified_fields": summary.verified_fields,
            "review_fields": summary.review_fields,
            "refused_fields": summary.refused_fields,
            "ocr_pages": summary.ocr_pages,
            "token_input": summary.token_input,
            "token_output": summary.token_output,
            "cost_usd": str(summary.cost_usd),
            "duration_ms": summary.duration_ms,
            "verified_citation_rate": summary.verified_citation_rate,
            "review_queue_rate": summary.review_queue_rate,
            "refusal_rate": summary.refusal_rate,
            "ocr_page_rate": summary.ocr_page_rate,
        }
        print(json.dumps(payload, indent=2))
        return run_exit_code(summary)

    if args.command == "revalidate":
        result = revalidate_verified(
            doc_ids=args.doc_ids,
            doc_type=args.doc_type,
            limit=args.limit,
            dry_run=args.dry_run,
        )
        print(
            json.dumps(
                {
                    "docs_checked": result.docs_checked,
                    "docs_failed": result.docs_failed,
                    "docs_skipped": result.docs_skipped,
                    "values_total": result.values_total,
                    "values_skipped": result.values_skipped,
                    "values_checked": result.values_checked,
                    "values_kept": result.values_kept,
                    "values_demoted": result.values_demoted,
                    "values_stale": result.values_stale,
                    "demoted_by_reason": result.demoted_by_reason,
                    "dry_run": result.dry_run,
                },
                indent=2,
            )
        )
        for line in revalidate_warnings(result):
            print(line, file=sys.stderr)
        return revalidate_exit_code(result)

    if args.command == "verify":
        report = verify_candidates_file(
            file_path=args.file,
            doc_id=args.doc_id,
            candidates_path=args.candidates,
            locale_hint=args.locale_hint,
        )
        print(report.model_dump_json(indent=2))
        return 1 if report.rejected else 0

    if args.command == "status":
        status_report = get_extract_status()
        payload = {
            "total_runs": status_report.total_runs,
            "runs_by_status": status_report.runs_by_status,
            "verified_extractions": status_report.verified_extractions,
            "pending_review_items": status_report.pending_review_items,
            "review_by_reason": status_report.review_by_reason,
            "registered_doc_types": list(status_report.registered_doc_types),
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "doc-types":
        specs = []
        for name in list_doc_types():
            spec = get_doc_type(name)
            specs.append(
                {
                    "name": spec.name,
                    "schema_version": spec.schema_version,
                    "description": spec.description,
                    "fields": [
                        {
                            "field_path": f.field_path,
                            "value_type": f.value_type,
                            "required": f.required,
                            "supports_scale": f.supports_scale,
                        }
                        for f in spec.fields
                    ],
                }
            )
        print(json.dumps({"doc_types": specs}, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
