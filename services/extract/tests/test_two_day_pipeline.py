import re
import shutil
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import SecretStr

from extract.config import ExtractSettings
from extract.models import CitationOutput, ExtractedFieldOutput, ExtractionOutput
from extract.runner import run_extract
from ingest_docs.config import IngestDocsSettings
from ingest_docs.runner import run_ingest
from llm_adapter import LLMRequest, LLMResponse, TokenUsage
from report.build import build_report
from report.config import ReportSettings
from sourcetrace_platform.db import get_connection

_TOKEN_RE = re.compile(r"\[(p(\d+)_t\d{4})\](\S+)")


def _fake_call_structured(
    request: LLMRequest[ExtractionOutput],
    **kwargs: object,
) -> LLMResponse[ExtractionOutput]:
    del kwargs
    tokens = _TOKEN_RE.findall(request.messages[1].content)
    token_id, page_num, word = tokens[0]
    parsed = ExtractionOutput(
        fields=[
            ExtractedFieldOutput(
                field_path="vendor_name",
                value=word,
                citation=CitationOutput(
                    page_num=int(page_num), token_ids=[token_id], source_quote=word
                ),
            )
        ]
    )
    return LLMResponse(
        parsed=parsed,
        raw_text=parsed.model_dump_json(),
        provider=request.provider,
        model=request.model,
        usage=TokenUsage(
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            estimated_cost_usd=Decimal("0.000010"),
            pricing_version="2026-12",
        ),
        latency_ms=1,
        attempts=1,
        prompt_sha256="e" * 64,
    )


def _run_day(
    base: ExtractSettings,
    *,
    data_dir: Path,
    dist_dir: Path,
) -> tuple[int, int, int]:
    """Run ingest, extract and report against one data dir; return failures and image counts."""
    ingest_settings = IngestDocsSettings(
        env="ci", database_url=base.database_url, data_dir=data_dir
    )
    extract_settings = base.model_copy(update={"data_dir": data_dir})
    ingest = run_ingest("synthetic", seed=42, synthetic_count=2, settings=ingest_settings)
    assert ingest.status == "completed"
    summary = run_extract(settings=extract_settings)
    report_settings = ReportSettings(
        env="ci",
        database_url=SecretStr(base.database_url.get_secret_value()),
        data_dir=data_dir,
        dist_dir=dist_dir,
        build_dir=dist_dir.parent / "build",
        site_base_url="https://site.example/",
    )
    build_report(report_settings, skip_sheets=True)
    images = sorted((dist_dir / "site").rglob("*.webp"))
    return summary.docs_failed, ingest.docs_ingested, len(images)


def test_second_day_with_empty_data_dir_and_populated_database_succeeds(
    clean_extract_env: ExtractSettings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("extract.engine.call_structured", _fake_call_structured)

    day1_data = tmp_path / "day1" / "data"
    failed1, ingested1, images1 = _run_day(
        clean_extract_env, data_dir=day1_data, dist_dir=tmp_path / "day1" / "dist"
    )
    assert failed1 == 0
    assert ingested1 == 2
    assert images1 >= 2

    # A fresh runner: nothing on disk, but the database remembers every document.
    day2_data = tmp_path / "day2" / "data"
    assert not day2_data.exists()
    shutil.rmtree(day1_data)
    failed2, ingested2, images2 = _run_day(
        clean_extract_env, data_dir=day2_data, dist_dir=tmp_path / "day2" / "dist"
    )
    assert ingested2 == 0
    assert failed2 == 0
    assert images2 == images1

    with get_connection("ingest_docs", settings=clean_extract_env) as conn:
        rows = conn.execute("SELECT file_path FROM ingest_docs.documents").fetchall()
    assert len(rows) == 2
    for (rel_path,) in rows:
        assert (day2_data / "ingest_docs" / rel_path).is_file()


def test_unchanged_extract_rerun_keeps_citation_ids_and_verified_at(
    clean_extract_env: ExtractSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("extract.engine.call_structured", _fake_call_structured)
    ingest_settings = IngestDocsSettings(
        env="ci", database_url=clean_extract_env.database_url, data_dir=clean_extract_env.data_dir
    )
    run_ingest("synthetic", seed=42, synthetic_count=2, settings=ingest_settings)

    def snapshot() -> list[tuple[object, ...]]:
        with get_connection("extract", settings=clean_extract_env) as conn:
            return conn.execute(
                "SELECT v.doc_id, v.field_path, v.verified_at, c.citation_id, "
                "c.extraction_id, c.bbox_norm, c.token_ids "
                "FROM extract.verified_extractions AS v "
                "JOIN extract.citations AS c USING (extraction_id) "
                "ORDER BY v.doc_id, v.field_path"
            ).fetchall()

    run_extract(settings=clean_extract_env)
    first = snapshot()
    assert first
    run_extract(settings=clean_extract_env, force=True)
    assert snapshot() == first


def test_report_builds_after_a_run_where_every_document_was_skipped(
    clean_extract_env: ExtractSettings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("extract.engine.call_structured", _fake_call_structured)
    day1_data = tmp_path / "day1" / "data"
    failed1, _ingested, images1 = _run_day(
        clean_extract_env, data_dir=day1_data, dist_dir=tmp_path / "day1" / "dist"
    )
    assert failed1 == 0 and images1 >= 2
    with get_connection("extract", settings=clean_extract_env) as conn:
        conn.execute("UPDATE extract.extraction_runs SET status = 'completed'")
        conn.commit()

    # A fresh runner: no data directory at all, so no page image exists anywhere.
    shutil.rmtree(day1_data)
    day2_data = tmp_path / "day2" / "data"
    ingest_settings = IngestDocsSettings(
        env="ci", database_url=clean_extract_env.database_url, data_dir=day2_data
    )
    run_ingest("synthetic", seed=42, synthetic_count=2, settings=ingest_settings)
    extract_settings = clean_extract_env.model_copy(update={"data_dir": day2_data})
    assert not list((day2_data / "artifacts").rglob("*.png"))

    def no_model(*_: object, **__: object) -> object:
        raise AssertionError("skipped documents must not reach the model")

    monkeypatch.setattr("extract.engine.call_structured", no_model)
    summary = run_extract(settings=extract_settings)
    assert (summary.docs_attempted, summary.docs_skipped, summary.docs_rendered) == (0, 2, 2)

    dist = tmp_path / "day2" / "dist"
    build_report(
        ReportSettings(
            env="ci",
            database_url=SecretStr(clean_extract_env.database_url.get_secret_value()),
            data_dir=day2_data,
            dist_dir=dist,
            build_dir=dist.parent / "build",
            site_base_url="https://site.example/",
        ),
        skip_sheets=True,
    )
    assert len(sorted((dist / "site").rglob("*.webp"))) == images1
