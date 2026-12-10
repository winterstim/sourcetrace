import hashlib
import json
import random
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
import pymupdf
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import SecretStr

from core_verify.models import BBoxNorm, NormalizedNumeric, VerifiedField
from mcp_bench import harness as harness_mod
from mcp_bench.__main__ import main as cli_main
from mcp_bench.config import MCPBenchSettings
from mcp_bench.harness import (
    RunnerDriverSpec,
    get_driver,
    register_driver,
)
from mcp_bench.manifest import load_manifest
from mcp_bench.models import (
    DocResultStatus,
    DocScore,
    DocSessionSnapshot,
    DriverExecutionResult,
    ExpectedFieldSpec,
    ManifestDocument,
    ToolEventRecord,
)
from mcp_bench.runner import run_benchmark
from mcp_bench.scorer import (
    build_runner_summary,
    compute_bbox_iou,
    compute_p95_latency_ms,
    derive_run_status,
    score_document,
)
from mcp_bench.store import load_benchmark_summary
from sourcetrace_platform.db import get_connection

_NORM_BOXES = st.builds(
    lambda x0, w, y0, h: (
        round(x0, 4),
        round(y0, 4),
        round(min(1.0, x0 + w), 4),
        round(min(1.0, y0 + h), 4),
    ),
    x0=st.floats(min_value=0.0, max_value=0.75),
    w=st.floats(min_value=0.02, max_value=0.2),
    y0=st.floats(min_value=0.0, max_value=0.75),
    h=st.floats(min_value=0.02, max_value=0.2),
)


@given(box_a=_NORM_BOXES, box_b=_NORM_BOXES)
def test_compute_bbox_iou_symmetry_bounds_and_disjoint_invariants(
    box_a: BBoxNorm,
    box_b: BBoxNorm,
) -> None:
    iou_ab = compute_bbox_iou(box_a, box_b)
    iou_ba = compute_bbox_iou(box_b, box_a)
    assert 0.0 <= iou_ab <= 1.0
    assert iou_ab == iou_ba
    assert compute_bbox_iou(box_a, box_a) == 1.0

    # Containment: box_a inside outer union box -> iou(box_a, outer) == area(box_a) / area(outer)
    outer: BBoxNorm = (
        min(box_a[0], box_b[0]),
        min(box_a[1], box_b[1]),
        max(box_a[2], box_b[2]),
        max(box_a[3], box_b[3]),
    )
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_outer = (outer[2] - outer[0]) * (outer[3] - outer[1])
    expected_ratio = round(area_a / area_outer, 6)
    assert abs(compute_bbox_iou(box_a, outer) - expected_ratio) <= 1e-6

    # Strictly disjoint boxes on the x-axis have IoU == 0.0
    left: BBoxNorm = (0.0, 0.0, 0.3, 0.5)
    right: BBoxNorm = (0.4, 0.0, 0.9, 0.5)
    assert compute_bbox_iou(left, right) == 0.0


@given(
    latencies=st.lists(st.integers(min_value=0, max_value=300_000), min_size=1, max_size=200),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_compute_p95_latency_ms_properties(latencies: list[int], seed: int) -> None:
    p95 = compute_p95_latency_ms(latencies)
    assert float(min(latencies)) <= p95 <= float(max(latencies))
    assert int(p95) in latencies

    shuffled = list(latencies)
    random.Random(seed).shuffle(shuffled)
    assert compute_p95_latency_ms(shuffled) == p95

    shifted = [x + 10 for x in latencies]
    assert compute_p95_latency_ms(shifted) >= p95

    assert compute_p95_latency_ms([latencies[0]]) == float(latencies[0])


@given(
    statuses=st.lists(
        st.sampled_from(["verified", "refused", "timeout", "error"]),
        min_size=1,
        max_size=20,
    ),
    billing_mode=st.sampled_from(["subscription", "api"]),
)
def test_runner_summary_conservation_and_billing_invariants(
    statuses: list[DocResultStatus],
    billing_mode: str,
) -> None:
    doc_scores: list[DocScore] = []
    for idx, status in enumerate(statuses):
        doc_id = f"{idx:064x}"
        doc = ManifestDocument(
            doc_id=doc_id,
            doc_type="custom_doc",
            mime_type="application/pdf",
            file_path=f"{idx}.pdf",
            page_count=1,
            expected_fields={
                "val": ExpectedFieldSpec(
                    value="ABC",
                    value_type="string",
                    currency=None,
                    page_num=1,
                    bbox_norm=(0.1, 0.1, 0.4, 0.2),
                )
            },
        )
        snap = DocSessionSnapshot(
            doc_id=doc_id,
            status="verified" if status == "verified" else "refused",
            attempts=1,
            refusal_count=1 if status == "refused" else 0,
            total_submitted_candidates=1,
            total_verified_candidates=1 if status == "verified" else 0,
            verified_fields=(
                [
                    VerifiedField(
                        field_path="val",
                        value_raw="ABC",
                        value_normalized="ABC",
                        value_type="string",
                        page_num=1,
                        token_ids=["p1_t0000"],
                        bbox_norm=(0.1, 0.1, 0.4, 0.2),
                        source_quote="ABC",
                        match_method="exact",
                        match_score=100.0,
                    )
                ]
                if status == "verified"
                else []
            ),
        )
        doc_scores.append(
            score_document(
                doc,
                DriverExecutionResult(
                    status=status,
                    client_version="1.0",
                    model_id="m1",
                    billing_mode="subscription" if billing_mode == "subscription" else "api",
                    latency_ms=10 + idx,
                    cost_usd=Decimal("0.015000"),
                    session=snap,
                ),
            )
        )

    now = datetime.now(UTC)
    row = build_runner_summary(
        run_id=uuid4(),
        run_key="v1:r:m:h",
        golden_set_id="v1",
        runner_name="test_runner",
        client_version="1.0",
        model_id="m1",
        billing_mode="subscription" if billing_mode == "subscription" else "api",
        config_hash="h",
        started_at=now,
        finished_at=now,
        doc_scores=doc_scores,
        total_wall_time_s=0.5,
    )
    assert (
        row.verified_docs + row.refused_docs + row.timeout_docs + row.error_docs == row.total_docs
    )
    assert 0.0 <= row.accuracy <= 1.0
    assert 0.0 <= row.verified_citation_rate <= 1.0
    assert 0.0 <= row.mean_iou <= 1.0
    assert 0.0 <= row.refusal_rate <= 1.0
    if billing_mode == "subscription":
        assert row.total_cost_usd == Decimal("0.000000")
    else:
        assert row.total_cost_usd == Decimal("0.015000") * len(statuses)

    expected_status = derive_run_status(doc_scores)
    assert row.status == expected_status


def test_score_document_currency_mismatch_and_nfkc_normalization() -> None:
    doc_id = "d" * 64
    doc = ManifestDocument(
        doc_id=doc_id,
        doc_type="custom_doc",
        mime_type="application/pdf",
        file_path="doc.pdf",
        page_count=1,
        expected_fields={
            "amount": ExpectedFieldSpec(
                value=100.0,
                value_type="currency",
                currency="EUR",
                page_num=1,
                bbox_norm=(0.1, 0.1, 0.3, 0.2),
            ),
            "label": ExpectedFieldSpec(
                value="Café   Total",
                value_type="string",
                currency=None,
                page_num=1,
                bbox_norm=(0.1, 0.3, 0.4, 0.4),
            ),
        },
    )
    snap = DocSessionSnapshot(
        doc_id=doc_id,
        status="verified",
        attempts=1,
        refusal_count=0,
        total_submitted_candidates=2,
        total_verified_candidates=2,
        verified_fields=[
            VerifiedField(
                field_path="amount",
                value_raw="$100.00",
                value_normalized=NormalizedNumeric(
                    amount_minor_units=10000,
                    currency="USD",  # mismatched currency vs expected EUR
                    scale_factor=1,
                    raw_numeric="100.00",
                ),
                value_type="currency",
                currency="USD",
                page_num=1,
                token_ids=["p1_t0000"],
                bbox_norm=(0.1, 0.1, 0.3, 0.2),
                source_quote="$100.00",
                match_method="normalized",
                match_score=100.0,
            ),
            VerifiedField(
                field_path="label",
                value_raw="Cafe\u0301 Total",
                value_normalized="Cafe\u0301 Total",  # decomposed NFKC equivalent
                value_type="string",
                page_num=1,
                token_ids=["p1_t0001"],
                bbox_norm=(0.1, 0.3, 0.4, 0.4),
                source_quote="Cafe\u0301 Total",
                match_method="normalized",
                match_score=100.0,
            ),
        ],
    )
    scored = score_document(
        doc,
        DriverExecutionResult(
            status="verified",
            client_version="1.0",
            model_id="m1",
            billing_mode="api",
            latency_ms=100,
            cost_usd=Decimal("0.010000"),
            session=snap,
        ),
    )
    by_field = {fs.field_path: fs for fs in scored.field_scores}
    assert by_field["amount"].value_matched is False
    assert by_field["label"].value_matched is True
    assert scored.matched_field_count == 1
    assert scored.cost_usd == Decimal("0.010000")


def test_db_schema_contracts_track_run_and_partial_rerun_replaces_without_duplication(
    clean_mcp_bench_db: MCPBenchSettings,
    golden_manifest_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Verify mcp_bench DB schema contracts
    with get_connection("mcp_bench", settings=clean_mcp_bench_db) as conn:
        cols_rows = conn.execute(
            """
            SELECT table_name, column_name
            FROM information_schema.columns
            WHERE table_schema = 'mcp_bench'
            """
        ).fetchall()
        cols_by_table: dict[str, set[str]] = {}
        for tbl, col in cols_rows:
            cols_by_table.setdefault(str(tbl), set()).add(str(col))

        assert {
            "run_id",
            "run_key",
            "golden_set_id",
            "runner_name",
            "client_version",
            "model_id",
            "billing_mode",
            "status",
            "config_hash",
            "started_at",
            "finished_at",
        }.issubset(cols_by_table["bench_runs"])
        assert {
            "result_id",
            "run_id",
            "doc_id",
            "status",
            "attempts",
            "refusal_count",
            "accuracy_score",
            "verified_citation_rate",
            "mean_iou",
            "latency_ms",
            "input_tokens",
            "output_tokens",
            "cost_usd",
            "extracted_json",
            "error_detail",
            "created_at",
        }.issubset(cols_by_table["doc_results"])
        assert {
            "event_id",
            "run_id",
            "doc_id",
            "seq",
            "tool_name",
            "accepted",
            "reason_code",
            "duration_ms",
            "created_at",
        }.issubset(cols_by_table["tool_events"])

        # CHECK constraint rejects invalid billing_mode
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                """
                INSERT INTO mcp_bench.bench_runs (
                    run_id, run_key, golden_set_id, runner_name,
                    model_id, billing_mode, status, config_hash
                ) VALUES (%s, 'bad', 'v1', 'r', 'm', 'free_tier', 'running', 'h')
                """,
                (uuid4(),),
            )
            conn.commit()
        conn.rollback()

    # 2. Partial run + rerun idempotency with non-empty tool_events + track_run("mcp_bench")
    loaded = load_manifest(golden_manifest_path)
    doc_a = loaded.manifest.documents[0]
    doc_b = loaded.manifest.documents[1]
    attempt_counts: dict[str, int] = {doc_a.doc_id: 0, doc_b.doc_id: 0}

    def _partial_then_complete(
        _manifest: object,
        doc: ManifestDocument,
        _settings: MCPBenchSettings,
        _model: str | None,
        _offline: bool,
        _run_id: UUID,
    ) -> DriverExecutionResult:
        attempt_counts[doc.doc_id] += 1
        if doc.doc_id == doc_b.doc_id and attempt_counts[doc.doc_id] == 1:
            return DriverExecutionResult(
                status="refused",
                client_version="synth-1.0",
                model_id="synth-m1",
                billing_mode="subscription",
                latency_ms=25,
                session=DocSessionSnapshot(
                    doc_id=doc.doc_id,
                    status="refused",
                    attempts=2,
                    refusal_count=2,
                    total_submitted_candidates=2,
                    total_verified_candidates=0,
                    tool_events=[
                        ToolEventRecord(
                            seq=1, tool_name="get_document", accepted=True, duration_ms=2
                        ),
                        ToolEventRecord(
                            seq=2,
                            tool_name="submit_extraction",
                            accepted=False,
                            reason_code="TOKEN_MISMATCH",
                            duration_ms=4,
                        ),
                    ],
                ),
                error_detail="initial refusal",
            )
        return DriverExecutionResult(
            status="verified",
            client_version="synth-1.0",
            model_id="synth-m1",
            billing_mode="subscription",
            latency_ms=40,
            session=DocSessionSnapshot(
                doc_id=doc.doc_id,
                status="verified",
                attempts=1,
                refusal_count=0,
                total_submitted_candidates=1,
                total_verified_candidates=1,
                tool_events=[
                    ToolEventRecord(seq=1, tool_name="get_document", accepted=True, duration_ms=1),
                    ToolEventRecord(seq=2, tool_name="get_page", accepted=True, duration_ms=3),
                    ToolEventRecord(
                        seq=3, tool_name="submit_extraction", accepted=True, duration_ms=5
                    ),
                    *(
                        [
                            ToolEventRecord(
                                seq=4, tool_name="search_text", accepted=True, duration_ms=2
                            )
                        ]
                        if doc.doc_id == doc_b.doc_id
                        else []
                    ),
                ],
            ),
        )

    prev_registry = dict(harness_mod._DRIVER_REGISTRY)
    prev_aliases = dict(harness_mod._RUNNER_ALIASES)
    try:
        register_driver(
            RunnerDriverSpec(
                runner_name="partial_replace_driver",
                billing_mode="subscription",
                default_model="synth-m1",
                probe_version=lambda _s: "synth-1.0",
                execute_doc=_partial_then_complete,
            )
        )

        # First execution: partial (doc_a verified, doc_b refused)
        first = run_benchmark(
            golden_manifest_path,
            runners=("partial_replace_driver",),
            doc_ids=(doc_a.doc_id, doc_b.doc_id),
            persist_db=True,
            settings=clean_mcp_bench_db,
        )
        assert first.runners[0].status == "partial"

        with get_connection("mcp_bench", settings=clean_mcp_bench_db) as conn:
            pr_rows = conn.execute(
                "SELECT service_name, status, metrics_json "
                "FROM platform.pipeline_runs ORDER BY started_at"
            ).fetchall()
            assert len(pr_rows) == 1
            assert pr_rows[0][0] == "mcp_bench"
            assert pr_rows[0][1] == "partial"

            doc_a_result_id_before = conn.execute(
                "SELECT result_id FROM mcp_bench.doc_results WHERE run_id = %s AND doc_id = %s",
                (first.runners[0].run_id, doc_a.doc_id),
            ).fetchone()
            assert doc_a_result_id_before is not None

        # Second execution: doc_a skipped, doc_b replaced cleanly with no duplicates
        second = run_benchmark(
            golden_manifest_path,
            runners=("partial_replace_driver",),
            doc_ids=(doc_a.doc_id, doc_b.doc_id),
            persist_db=True,
            settings=clean_mcp_bench_db,
        )
        assert second.runners[0].run_id == first.runners[0].run_id
        assert second.runners[0].status == "completed"
        assert attempt_counts[doc_a.doc_id] == 1
        assert attempt_counts[doc_b.doc_id] == 2

        with get_connection("mcp_bench", settings=clean_mcp_bench_db) as conn:
            run_cnt = conn.execute("SELECT COUNT(*) FROM mcp_bench.bench_runs").fetchone()
            res_cnt = conn.execute("SELECT COUNT(*) FROM mcp_bench.doc_results").fetchone()
            ev_a_cnt = conn.execute(
                "SELECT COUNT(*) FROM mcp_bench.tool_events WHERE run_id = %s AND doc_id = %s",
                (second.runners[0].run_id, doc_a.doc_id),
            ).fetchone()
            ev_b_cnt = conn.execute(
                "SELECT COUNT(*) FROM mcp_bench.tool_events WHERE run_id = %s AND doc_id = %s",
                (second.runners[0].run_id, doc_b.doc_id),
            ).fetchone()
            doc_a_result_id_after = conn.execute(
                "SELECT result_id FROM mcp_bench.doc_results WHERE run_id = %s AND doc_id = %s",
                (second.runners[0].run_id, doc_a.doc_id),
            ).fetchone()
            pr_rows2 = conn.execute(
                "SELECT status FROM platform.pipeline_runs ORDER BY started_at"
            ).fetchall()

            assert run_cnt == (1,)
            assert res_cnt == (2,)
            assert ev_a_cnt == (3,)
            assert ev_b_cnt == (4,)  # replaced old 2 failed events with 4 verified events
            assert doc_a_result_id_after == doc_a_result_id_before
            assert [r[0] for r in pr_rows2] == ["partial", "completed"]

        # Verify load_benchmark_summary with golden_set_id filter and CLI report from DB
        loaded_summary = load_benchmark_summary(
            clean_mcp_bench_db, loaded_manifest=loaded, golden_set_id=loaded.manifest.golden_set_id
        )
        assert len(loaded_summary.runners) == 1
        assert loaded_summary.runners[0].verified_docs == 2

        empty_summary = load_benchmark_summary(
            clean_mcp_bench_db, loaded_manifest=loaded, golden_set_id="nonexistent-set"
        )
        assert empty_summary.runners == []

        rc = cli_main(
            [
                "report",
                "--manifest",
                str(golden_manifest_path),
                "--golden-set-id",
                loaded.manifest.golden_set_id,
                "--output-dir",
                str(clean_mcp_bench_db.artifacts_dir / "db_report"),
            ]
        )
        assert rc == 0
        capsys.readouterr()
        assert (clean_mcp_bench_db.artifacts_dir / "db_report" / "benchmark_summary.json").is_file()

        # Verify track_run records 'failed' with secret-redacted error_summary if driver explodes
        assert clean_mcp_bench_db.database_url is not None
        db_url = clean_mcp_bench_db.database_url.get_secret_value()

        def _boom_driver(*_args: object, **_kwargs: object) -> DriverExecutionResult:
            raise RuntimeError(f"boom with secret {db_url}")

        register_driver(
            RunnerDriverSpec(
                runner_name="exploding_driver",
                billing_mode="subscription",
                default_model="boom-m1",
                probe_version=lambda _s: "boom-1.0",
                execute_doc=_boom_driver,
            )
        )
        with pytest.raises(RuntimeError, match="boom"):
            run_benchmark(
                golden_manifest_path,
                runners=("exploding_driver",),
                doc_ids=(doc_a.doc_id,),
                persist_db=True,
                settings=MCPBenchSettings(
                    env="ci",
                    database_url=SecretStr(db_url),
                    data_dir=clean_mcp_bench_db.data_dir,
                    artifacts_dir=clean_mcp_bench_db.artifacts_dir,
                ),
            )
        with get_connection("mcp_bench", settings=clean_mcp_bench_db) as conn:
            failed_row = conn.execute(
                "SELECT status, error_summary FROM platform.pipeline_runs "
                "ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            assert failed_row is not None
            assert failed_row[0] == "failed"
            assert "postgres" not in str(failed_row[1]) or "***REDACTED***" in str(failed_row[1])

            bench_failed_row = conn.execute(
                "SELECT status, finished_at FROM mcp_bench.bench_runs "
                "WHERE runner_name = 'exploding_driver' ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            assert bench_failed_row is not None
            assert bench_failed_row[0] == "failed"
            assert bench_failed_row[1] is not None
    finally:
        harness_mod._DRIVER_REGISTRY.clear()
        harness_mod._DRIVER_REGISTRY.update(prev_registry)
        harness_mod._RUNNER_ALIASES.clear()
        harness_mod._RUNNER_ALIASES.update(prev_aliases)


def test_extensibility_custom_driver_and_custom_manifest_without_core_edits(
    tmp_path: Path,
) -> None:
    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "Customs Manifest ID: CUST-2026-88", fontsize=12)
    page.insert_text((72, 130), "Declared Gross Weight: 1250 kg", fontsize=12)
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    doc_id = hashlib.sha256(pdf_bytes).hexdigest()
    docs_dir = tmp_path / "custom_domain"
    docs_dir.mkdir()
    (docs_dir / "custom.pdf").write_bytes(pdf_bytes)
    (docs_dir / "custom.truth.json").write_text(
        json.dumps(
            {
                "doc_id": doc_id,
                "locale_hint": "en_GB",
                "expected_fields": {
                    "manifest_code": {
                        "value": "CUST-2026-88",
                        "value_type": "string",
                        "currency": None,
                        "page_num": 1,
                        "bbox_norm": [0.1, 0.1, 0.6, 0.2],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    manifest_path = docs_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "golden_set_id": "customs-domain-v1",
                "docs": [
                    {
                        "doc_id": doc_id,
                        "doc_type": "customs_declaration",
                        "mime_type": "application/pdf",
                        "file_path": "custom.pdf",
                        "page_count": 1,
                        "locale_hint": "en_GB",
                        "ground_truth_path": "custom.truth.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    prev_registry = dict(harness_mod._DRIVER_REGISTRY)
    prev_aliases = dict(harness_mod._RUNNER_ALIASES)
    try:
        register_driver(
            RunnerDriverSpec(
                runner_name="synthetic_custom_driver",
                billing_mode="api",
                default_model="custom-model-v2",
                probe_version=lambda _s: "custom-cli 9.9.9",
                execute_doc=lambda _m, doc, _s, model, _off, _rid: DriverExecutionResult(
                    status="verified",
                    client_version="custom-cli 9.9.9",
                    model_id=model or "custom-model-v2",
                    billing_mode="api",
                    latency_ms=35,
                    input_tokens=111,
                    output_tokens=22,
                    cost_usd=Decimal("0.002500"),
                    session=DocSessionSnapshot(
                        doc_id=doc.doc_id,
                        status="verified",
                        attempts=1,
                        refusal_count=0,
                        total_submitted_candidates=1,
                        total_verified_candidates=1,
                        verified_fields=[
                            VerifiedField(
                                field_path="manifest_code",
                                value_raw="CUST-2026-88",
                                value_normalized="CUST-2026-88",
                                value_type="string",
                                page_num=1,
                                token_ids=["p1_t0003"],
                                bbox_norm=(0.1, 0.1, 0.6, 0.2),
                                source_quote="CUST-2026-88",
                                match_method="exact",
                                match_score=100.0,
                            )
                        ],
                    ),
                ),
            ),
            aliases=("synth_custom",),
        )
        assert get_driver("synth_custom").runner_name == "synthetic_custom_driver"

        summary = run_benchmark(
            manifest_path,
            runners=("synth_custom", "claude"),
            offline=True,
            persist_db=False,
            output_dir=tmp_path / "custom_out",
            settings=MCPBenchSettings(env="ci", data_dir=tmp_path / "data"),
        )
        assert summary.golden_set_id == "customs-domain-v1"
        assert len(summary.runners) == 2
        custom_row = next(r for r in summary.runners if r.runner_name == "synthetic_custom_driver")
        assert custom_row.verified_docs == 1
        assert custom_row.accuracy == 1.0
        assert custom_row.total_cost_usd == Decimal("0.002500")
        assert (tmp_path / "custom_out" / "benchmark_summary.json").is_file()
        assert (tmp_path / "custom_out" / "benchmark_comparison.md").is_file()
    finally:
        harness_mod._DRIVER_REGISTRY.clear()
        harness_mod._DRIVER_REGISTRY.update(prev_registry)
        harness_mod._RUNNER_ALIASES.clear()
        harness_mod._RUNNER_ALIASES.update(prev_aliases)


def test_load_benchmark_summary_without_manifest_and_pipeline_status_mapping(
    clean_mcp_bench_db: MCPBenchSettings,
    tmp_path: Path,
) -> None:
    # Build a 2-doc manifest where doc1 has 1 expected field (0 matched) and doc2 has 3 (3 matched)
    # so micro-average (3/4 = 0.75) != macro-average ((0.0 + 1.0)/2 = 0.5).
    docs_dir = tmp_path / "micro_bench"
    docs_dir.mkdir()
    doc_entries = []
    specs_by_id: dict[str, dict[str, dict[str, object]]] = {}

    for idx, field_count in ((1, 1), (2, 3)):
        pdf = pymupdf.open()
        page = pdf.new_page(width=612, height=792)
        expected_fields: dict[str, dict[str, object]] = {}
        for f_idx in range(field_count):
            val = f"VAL-{idx}-{f_idx}"
            page.insert_text((72, 80 + f_idx * 30), val, fontsize=12)
            expected_fields[f"field_{f_idx}"] = {
                "value": val,
                "value_type": "string",
                "currency": None,
                "page_num": 1,
                "bbox_norm": [0.1, 0.1, 0.5, 0.2],
            }
        raw = pdf.tobytes()
        pdf.close()
        did = hashlib.sha256(raw).hexdigest()
        (docs_dir / f"{did}.pdf").write_bytes(raw)
        specs_by_id[did] = expected_fields
        doc_entries.append(
            {
                "doc_id": did,
                "doc_type": f"custom_type_{idx}",
                "mime_type": "application/pdf",
                "file_path": f"{did}.pdf",
                "page_count": 1,
                "expected_fields": expected_fields,
            }
        )

    manifest_path = docs_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"golden_set_id": "micro-v1", "documents": doc_entries}),
        encoding="utf-8",
    )

    def _mixed_exec(
        _manifest: object,
        doc: ManifestDocument,
        _settings: MCPBenchSettings,
        _model: str | None,
        _offline: bool,
        _run_id: UUID,
    ) -> DriverExecutionResult:
        if len(doc.expected_fields) == 1:
            return DriverExecutionResult(
                status="refused",
                client_version="m-1.0",
                model_id="m-model",
                billing_mode="subscription",
                latency_ms=10,
                session=DocSessionSnapshot(
                    doc_id=doc.doc_id,
                    status="refused",
                    attempts=1,
                    refusal_count=1,
                    total_submitted_candidates=1,
                    total_verified_candidates=0,
                    verified_fields=[],
                ),
            )
        return DriverExecutionResult(
            status="verified",
            client_version="m-1.0",
            model_id="m-model",
            billing_mode="subscription",
            latency_ms=20,
            session=DocSessionSnapshot(
                doc_id=doc.doc_id,
                status="verified",
                attempts=1,
                refusal_count=0,
                total_submitted_candidates=3,
                total_verified_candidates=3,
                verified_fields=[
                    VerifiedField(
                        field_path=fp,
                        value_raw=str(spec["value"]),
                        value_normalized=str(spec["value"]),
                        value_type="string",
                        page_num=1,
                        token_ids=[f"p1_t{i:04d}"],
                        bbox_norm=(0.1, 0.1, 0.5, 0.2),
                        source_quote=str(spec["value"]),
                        match_method="exact",
                        match_score=100.0,
                    )
                    for i, (fp, spec) in enumerate(specs_by_id[doc.doc_id].items())
                ],
            ),
        )

    def _always_fail_exec(
        _manifest: object,
        doc: ManifestDocument,
        _settings: MCPBenchSettings,
        _model: str | None,
        _offline: bool,
        _run_id: UUID,
    ) -> DriverExecutionResult:
        return DriverExecutionResult(
            status="error",
            client_version="f-1.0",
            model_id="f-model",
            billing_mode="subscription",
            latency_ms=5,
            error_detail="failed",
        )

    def _always_pass_exec(
        _manifest: object,
        doc: ManifestDocument,
        _settings: MCPBenchSettings,
        _model: str | None,
        _offline: bool,
        _run_id: UUID,
    ) -> DriverExecutionResult:
        return DriverExecutionResult(
            status="verified",
            client_version="p-1.0",
            model_id="p-model",
            billing_mode="subscription",
            latency_ms=5,
            session=DocSessionSnapshot(
                doc_id=doc.doc_id,
                status="verified",
                attempts=1,
                refusal_count=0,
                total_submitted_candidates=1,
                total_verified_candidates=1,
            ),
        )

    prev_registry = dict(harness_mod._DRIVER_REGISTRY)
    prev_aliases = dict(harness_mod._RUNNER_ALIASES)
    try:
        register_driver(
            RunnerDriverSpec(
                runner_name="micro_driver",
                billing_mode="subscription",
                default_model="m-model",
                probe_version=lambda _s: "m-1.0",
                execute_doc=_mixed_exec,
            )
        )
        register_driver(
            RunnerDriverSpec(
                runner_name="always_fail_driver",
                billing_mode="subscription",
                default_model="f-model",
                probe_version=lambda _s: "f-1.0",
                execute_doc=_always_fail_exec,
            )
        )
        register_driver(
            RunnerDriverSpec(
                runner_name="always_pass_driver",
                billing_mode="subscription",
                default_model="p-model",
                probe_version=lambda _s: "p-1.0",
                execute_doc=_always_pass_exec,
            )
        )

        # Verify the summary preserves micro-average and document type without a loaded manifest.
        summary = run_benchmark(
            manifest_path,
            runners=("micro_driver",),
            persist_db=True,
            settings=clean_mcp_bench_db,
        )
        assert summary.runners[0].accuracy == 0.75

        reloaded_no_manifest = load_benchmark_summary(
            clean_mcp_bench_db, loaded_manifest=None, golden_set_id="micro-v1"
        )
        r_row = reloaded_no_manifest.runners[0]
        assert r_row.accuracy == 0.75
        assert {d.doc_id: d.doc_type for d in r_row.doc_scores} == {
            entry["doc_id"]: entry["doc_type"] for entry in doc_entries
        }
        assert sum(d.expected_field_count for d in r_row.doc_scores) == 4
        assert sum(d.matched_field_count for d in r_row.doc_scores) == 3
        assert all(d.field_scores for d in r_row.doc_scores)

        # 2. Mixed runners (completed + failed) -> platform.pipeline_runs status == 'partial'
        mixed_summary = run_benchmark(
            manifest_path,
            runners=("always_pass_driver", "always_fail_driver"),
            persist_db=True,
            settings=clean_mcp_bench_db,
        )
        assert [r.status for r in mixed_summary.runners] == ["completed", "failed"]
        with get_connection("mcp_bench", settings=clean_mcp_bench_db) as conn:
            pr_mixed = conn.execute(
                "SELECT status FROM platform.pipeline_runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            assert pr_mixed == ("partial",)

        # 3. All-failed runners -> platform.pipeline_runs status == 'failed' & artifacts written
        failed_summary = run_benchmark(
            manifest_path,
            runners=("always_fail_driver",),
            persist_db=True,
            settings=clean_mcp_bench_db,
        )
        assert failed_summary.runners[0].status == "failed"
        with get_connection("mcp_bench", settings=clean_mcp_bench_db) as conn:
            pr_failed = conn.execute(
                "SELECT status FROM platform.pipeline_runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            assert pr_failed == ("failed",)
    finally:
        harness_mod._DRIVER_REGISTRY.clear()
        harness_mod._DRIVER_REGISTRY.update(prev_registry)
        harness_mod._RUNNER_ALIASES.clear()
        harness_mod._RUNNER_ALIASES.update(prev_aliases)
