"""Revalidation skips only a source that is gone; every other error counts as a failure."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_r7_revalidate_parity import _seed

from core_verify import DocumentParseError
from extract.__main__ import main, revalidate_exit_code, revalidate_warnings
from extract.config import ExtractSettings
from extract.models import DocumentInput, RevalidationSummary
from extract.runner import revalidate_verified

ROOT = Path(__file__).resolve().parents[3]


def _raise(exc: Exception) -> Callable[..., Any]:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise exc

    return fail


@pytest.mark.parametrize("exc", [FileNotFoundError("gone"), NotADirectoryError("not a dir")])
def test_a_source_that_is_gone_is_skipped_and_its_values_are_counted(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    _seed(clean_extract_env, seed_docs)
    monkeypatch.setattr("extract.runner.parse_verified_document", _raise(exc))
    result = revalidate_verified(settings=clean_extract_env, dry_run=True)
    assert (result.docs_skipped, result.docs_failed, result.docs_checked) == (1, 0, 0)
    assert (result.values_skipped, result.values_total, result.values_checked) == (1, 1, 0)


@pytest.mark.parametrize(
    "exc",
    [
        DocumentParseError("Invalid PDF header"),
        PermissionError("denied"),
        IsADirectoryError("a directory"),
        OSError("input/output error"),
    ],
)
def test_an_unreadable_source_is_a_failure_not_a_skip(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    _seed(clean_extract_env, seed_docs)
    monkeypatch.setattr("extract.runner.parse_verified_document", _raise(exc))
    result = revalidate_verified(settings=clean_extract_env, dry_run=True)
    assert (result.docs_skipped, result.docs_failed, result.docs_checked) == (0, 1, 0)
    assert (result.values_skipped, result.values_total) == (0, 1)


def test_a_clean_run_counts_every_value_and_skips_none(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
) -> None:
    _seed(clean_extract_env, seed_docs)
    result = revalidate_verified(settings=clean_extract_env, dry_run=True)
    assert (result.values_total, result.values_checked, result.values_skipped) == (1, 1, 0)
    assert revalidate_exit_code(result) == 0
    assert revalidate_warnings(result) == []


def _summary(**kw: int) -> RevalidationSummary:
    return RevalidationSummary(**kw)


def test_a_skipped_document_is_announced_as_a_workflow_warning() -> None:
    lines = revalidate_warnings(
        _summary(
            docs_checked=3, docs_skipped=2, values_total=10, values_checked=8, values_skipped=2
        )
    )
    assert len(lines) == 1
    assert lines[0].startswith("::warning")
    assert "2 document" in lines[0] and "2 stored value" in lines[0]


@pytest.mark.parametrize(
    ("summary", "code"),
    [
        (_summary(docs_checked=3, values_total=10, values_checked=10), 0),
        (_summary(), 0),
        (
            _summary(
                docs_checked=3, docs_skipped=1, values_total=10, values_checked=8, values_skipped=2
            ),
            0,
        ),
        # exactly half is not more than half
        (
            _summary(
                docs_checked=1, docs_skipped=1, values_total=10, values_checked=5, values_skipped=5
            ),
            0,
        ),
        # a high skip share only warns
        (
            _summary(
                docs_checked=1, docs_skipped=1, values_total=10, values_checked=4, values_skipped=6
            ),
            0,
        ),
        # every source is gone: only the warning is raised
        (_summary(docs_skipped=2, values_total=4, values_skipped=4), 0),
        (_summary(docs_failed=1, docs_checked=2, values_total=4, values_checked=3), 3),
    ],
)
def test_revalidation_exits_non_zero_only_when_a_document_failed(
    summary: RevalidationSummary, code: int
) -> None:
    assert revalidate_exit_code(summary) == code


def test_the_cli_prints_the_warning_to_stderr_and_exits_zero_when_every_source_is_gone(
    clean_extract_env: ExtractSettings,
    seed_docs: Callable[[list[DocumentInput]], None],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    doc = _seed(clean_extract_env, seed_docs)
    doc.file_path.unlink()
    monkeypatch.setenv("DATABASE_URL", clean_extract_env.database_url.get_secret_value())
    assert main(["revalidate", "--doc-id", doc.doc_id, "--dry-run"]) == 0
    captured = capsys.readouterr()
    assert any(line.startswith("::warning") for line in captured.err.splitlines())
    payload = json.loads(captured.out)
    assert payload["docs_skipped"] == 1 and payload["values_skipped"] == 1


# --- the workflow keeps older source files between runs --------------------------------------


def test_the_daily_pipeline_restores_before_ingest_and_saves_right_after_it() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/daily-pipeline.yml").read_text())
    steps = workflow["jobs"]["build"]["steps"]
    names = [step.get("name") for step in steps]
    sha = "55cc8345863c7cc4c66a329aec7e433d2d1c52a9"
    restore = next(s for s in steps if str(s.get("uses", "")).startswith("actions/cache/restore@"))
    save = next(s for s in steps if str(s.get("uses", "")).startswith("actions/cache/save@"))
    assert restore["uses"].split("@")[1].startswith(sha)
    assert save["uses"].split("@")[1].startswith(sha)
    assert not any(str(s.get("uses", "")).startswith("actions/cache@") for s in steps)
    assert restore["with"]["path"] == save["with"]["path"] == "data/ingest_docs"
    assert "github.run_id" in restore["with"]["key"]
    assert restore["with"]["key"] == save["with"]["key"]
    assert restore["with"]["restore-keys"].strip().startswith("ingest-docs-")
    assert steps.index(restore) < names.index("Ingest documents")
    assert steps.index(save) == names.index("Ingest documents") + 2
    assert save["if"] == (
        "always() && steps.ingest.outcome == 'success'"
        " && steps.ingest_cache.outputs.has_docs == 'true'"
    )
    ingest = next(s for s in steps if s.get("name") == "Ingest documents")
    assert ingest["id"] == "ingest"
    check = steps[names.index("Ingest documents") + 1]
    assert check["id"] == "ingest_cache" and check.get("if") == "always()"


def test_a_high_skip_share_warns_and_names_it() -> None:
    lines = revalidate_warnings(
        _summary(
            docs_checked=1, docs_skipped=3, values_total=10, values_checked=2, values_skipped=8
        )
    )
    assert "More than half" in lines[0]
