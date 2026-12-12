from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from hypothesis import given
from hypothesis import strategies as st

from core_verify.models import BBoxNorm, NormalizedNumeric, VerifiedField
from mcp_bench.models import (
    BenchmarkSummary,
    DocSessionSnapshot,
    DriverExecutionResult,
    ExpectedFieldSpec,
    ManifestDocument,
    ToolEventRecord,
)
from mcp_bench.scorer import (
    build_runner_summary,
    compute_bbox_iou,
    compute_p95_latency_ms,
    render_comparison_markdown,
    score_document,
    write_benchmark_artifacts,
)

_NORM_BOXES = st.builds(
    lambda x0, w, y0, h: (
        round(x0, 4),
        round(y0, 4),
        round(min(1.0, x0 + w), 4),
        round(min(1.0, y0 + h), 4),
    ),
    x0=st.floats(min_value=0.0, max_value=0.8),
    w=st.floats(min_value=0.01, max_value=0.2),
    y0=st.floats(min_value=0.0, max_value=0.8),
    h=st.floats(min_value=0.01, max_value=0.2),
)


def test_compute_bbox_iou_known_cases() -> None:
    assert compute_bbox_iou((0.1, 0.1, 0.5, 0.5), (0.1, 0.1, 0.5, 0.5)) == 1.0
    assert compute_bbox_iou((0.0, 0.0, 0.2, 0.2), (0.5, 0.5, 0.8, 0.8)) == 0.0
    # Two 0.2x0.2 squares overlapping on 0.1x0.2 (area 0.02), union = 0.04+0.04-0.02 = 0.06
    iou = compute_bbox_iou((0.0, 0.0, 0.2, 0.2), (0.1, 0.0, 0.3, 0.2))
    assert abs(iou - (1.0 / 3.0)) < 1e-5


@given(box_a=_NORM_BOXES, box_b=_NORM_BOXES)
def test_compute_bbox_iou_properties(box_a: BBoxNorm, box_b: BBoxNorm) -> None:
    iou_ab = compute_bbox_iou(box_a, box_b)
    iou_ba = compute_bbox_iou(box_b, box_a)
    assert 0.0 <= iou_ab <= 1.0
    assert iou_ab == iou_ba
    assert compute_bbox_iou(box_a, box_a) == 1.0


def test_score_document_accuracy_iou_and_subscription_cost() -> None:
    doc_id = "b" * 64
    doc = ManifestDocument(
        doc_id=doc_id,
        doc_type="custom_doc",
        mime_type="application/pdf",
        file_path="doc.pdf",
        page_count=2,
        locale_hint="en_US",
        expected_fields={
            "amount_due": ExpectedFieldSpec(
                value=125.50,
                value_type="currency",
                currency="USD",
                page_num=1,
                bbox_norm=(0.1, 0.1, 0.3, 0.2),
            ),
            "issue_date": ExpectedFieldSpec(
                value="2026-03-10",
                value_type="date",
                currency=None,
                page_num=2,
                bbox_norm=(0.4, 0.4, 0.6, 0.5),
            ),
            "missing_field": ExpectedFieldSpec(
                value="ABC",
                value_type="string",
                currency=None,
                page_num=1,
                bbox_norm=(0.1, 0.7, 0.2, 0.8),
            ),
        },
    )
    snap = DocSessionSnapshot(
        doc_id=doc_id,
        status="verified",
        attempts=2,
        refusal_count=1,
        total_submitted_candidates=4,
        total_verified_candidates=3,
        verified_fields=[
            VerifiedField(
                field_path="amount_due",
                value_raw="$125.50",
                value_normalized=NormalizedNumeric(
                    amount_minor_units=12550,
                    currency="USD",
                    scale_factor=1,
                    raw_numeric="125.50",
                ),
                value_type="currency",
                currency="USD",
                page_num=1,
                token_ids=["p1_t0001"],
                bbox_norm=(0.1, 0.1, 0.3, 0.2),
                source_quote="$125.50",
                match_method="normalized",
                match_score=100.0,
            ),
            VerifiedField(
                field_path="issue_date",
                value_raw="2026-03-10",
                value_normalized="2026-03-10",
                value_type="date",
                page_num=1,  # wrong page -> page_matched=False, iou=0.0
                token_ids=["p1_t0002"],
                bbox_norm=(0.4, 0.4, 0.6, 0.5),
                source_quote="2026-03-10",
                match_method="exact",
                match_score=100.0,
            ),
        ],
        tool_events=[
            ToolEventRecord(seq=1, tool_name="get_document", accepted=True, duration_ms=10),
            ToolEventRecord(seq=2, tool_name="submit_extraction", accepted=True, duration_ms=20),
        ],
    )
    driver_res = DriverExecutionResult(
        status="verified",
        client_version="1.0.0",
        model_id="test-model",
        billing_mode="subscription",
        latency_ms=420,
        input_tokens=100,
        output_tokens=40,
        cost_usd=Decimal("9.999999"),  # must be zeroed for subscription
        session=snap,
    )

    scored = score_document(doc, driver_res)
    assert scored.matched_field_count == 1
    assert scored.expected_field_count == 3
    assert scored.accuracy_score == round(1 / 3, 4)
    assert scored.verified_citation_rate == 0.75
    assert scored.mean_iou == round(1.0 / 3.0, 4)
    assert scored.cost_usd == Decimal("0.000000")
    assert scored.tool_call_count == 2


def test_p95_summary_and_artifact_generation(tmp_path: Path) -> None:
    assert compute_p95_latency_ms([]) == 0.0
    assert compute_p95_latency_ms([100, 200, 300, 400, 500]) == 500.0
    assert compute_p95_latency_ms(list(range(1, 21))) == 19.0

    doc_id = "c" * 64
    doc = ManifestDocument(
        doc_id=doc_id,
        doc_type="custom_doc",
        mime_type="application/pdf",
        file_path="doc.pdf",
        page_count=1,
        expected_fields={},
    )
    d_score = score_document(
        doc,
        DriverExecutionResult(
            status="verified",
            client_version="claude 2.1",
            model_id="sonnet",
            billing_mode="subscription",
            latency_ms=250,
            input_tokens=50,
            output_tokens=20,
            session=DocSessionSnapshot(
                doc_id=doc_id,
                status="verified",
                attempts=1,
                refusal_count=0,
                total_submitted_candidates=1,
                total_verified_candidates=1,
            ),
        ),
    )
    now = datetime.now(UTC)
    row = build_runner_summary(
        run_id=uuid4(),
        run_key="v1.0:claude_cli:sonnet:abc",
        golden_set_id="v1.0",
        runner_name="claude_cli",
        client_version="claude 2.1",
        model_id="sonnet",
        billing_mode="subscription",
        config_hash="abc",
        started_at=now,
        finished_at=now,
        doc_scores=[d_score],
        total_wall_time_s=0.25,
    )
    summary = BenchmarkSummary(golden_set_id="v1.0", generated_at=now, runners=[row])
    json_path, md_path = write_benchmark_artifacts(summary, tmp_path)
    assert json_path.is_file()
    assert md_path.is_file()
    reloaded = BenchmarkSummary.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert reloaded.runners[0].runner_name == "claude_cli"
    md_text = md_path.read_text(encoding="utf-8")
    assert "claude_cli" in md_text
    assert "| Runner |" in md_text
    assert md_text == render_comparison_markdown(summary)


def test_score_quantizes_cost_handles_empty_unverified_and_escapes_markdown() -> None:
    doc = ManifestDocument(
        doc_id="e" * 64,
        doc_type="custom_doc",
        mime_type="application/pdf",
        file_path="doc.pdf",
        page_count=1,
        expected_fields={},
    )
    scored = score_document(
        doc,
        DriverExecutionResult(
            status="refused",
            client_version="v1|beta\nnext",
            model_id="model|a\nb",
            billing_mode="api",
            latency_ms=10,
            cost_usd=Decimal("0.0012345678"),
            session=None,
        ),
    )
    assert scored.accuracy_score == 0.0
    assert scored.cost_usd == Decimal("0.001235")

    now = datetime.now(UTC)
    row = build_runner_summary(
        run_id=uuid4(),
        run_key="v1:compat:m:h",
        golden_set_id="v1\nline",
        runner_name="runner|1",
        client_version="v1|beta\nnext",
        model_id="model|a\nb",
        billing_mode="api",
        config_hash="h",
        started_at=now,
        finished_at=now,
        doc_scores=[scored],
        total_wall_time_s=0.1,
    )
    md = render_comparison_markdown(
        BenchmarkSummary(golden_set_id="v1\nline", generated_at=now, runners=[row])
    )
    assert "runner\\|1" in md
    assert "v1\\|beta next" in md
    assert "model\\|a b" in md
    assert "# Benchmark Comparison (v1 line)" in md
