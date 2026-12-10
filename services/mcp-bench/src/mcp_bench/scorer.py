import math
import unicodedata
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import UUID

from core_verify.models import BBoxNorm, NormalizedNumeric, VerifiedField
from mcp_bench.files import atomic_write_text
from mcp_bench.models import (
    BenchmarkSummary,
    BillingMode,
    DocScore,
    DocSessionSnapshot,
    DriverExecutionResult,
    ExpectedFieldSpec,
    FieldScore,
    ManifestDocument,
    RunnerComparisonRow,
    RunStatus,
)


def compute_bbox_iou(box_a: BBoxNorm, box_b: BBoxNorm) -> float:
    """Compute Intersection-over-Union (IoU) in [0.0, 1.0] between two normalized boxes."""
    ix0 = max(box_a[0], box_b[0])
    iy0 = max(box_a[1], box_b[1])
    ix1 = min(box_a[2], box_b[2])
    iy1 = min(box_a[3], box_b[3])

    inter_w = max(0.0, ix1 - ix0)
    inter_h = max(0.0, iy1 - iy0)
    inter_area = inter_w * inter_h

    area_a = max(0.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(0.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    union_area = area_a + area_b - inter_area

    if union_area <= 0.0:
        return 0.0
    return round(max(0.0, min(1.0, inter_area / union_area)), 6)


def _normalize_text_for_match(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def _format_verified_value(verified: VerifiedField) -> str:
    if isinstance(verified.value_normalized, NormalizedNumeric):
        return verified.value_normalized.raw_numeric
    return str(verified.value_normalized)


def _values_match(expected: ExpectedFieldSpec, verified: VerifiedField) -> bool:
    if expected.value_type in ("number", "currency"):
        if not isinstance(verified.value_normalized, NormalizedNumeric):
            return False
        try:
            exp_dec = Decimal(str(expected.value))
        except InvalidOperation:
            return False
        exp_minor = int((exp_dec * Decimal(100)).to_integral_value())
        if verified.value_normalized.amount_minor_units != exp_minor:
            return False
        if expected.currency is not None:
            actual_curr = (verified.currency or "").strip().upper()
            if actual_curr != expected.currency.strip().upper():
                return False
        return True

    if expected.value_type == "date":
        return str(verified.value_normalized).strip() == str(expected.value).strip()

    return _normalize_text_for_match(str(verified.value_normalized)) == _normalize_text_for_match(
        str(expected.value)
    )


def score_document(
    doc: ManifestDocument,
    driver_result: DriverExecutionResult,
) -> DocScore:
    """Deterministically score verified extractions and telemetry against golden expectations."""
    session: DocSessionSnapshot | None = driver_result.session
    verified_list = list(session.verified_fields) if session is not None else []
    verified_by_path: dict[str, VerifiedField] = {vf.field_path: vf for vf in verified_list}

    field_scores: list[FieldScore] = []
    matched_count = 0
    iou_values: list[float] = []

    for field_path, expected in doc.expected_fields.items():
        vf = verified_by_path.get(field_path)
        if vf is None:
            field_scores.append(
                FieldScore(
                    field_path=field_path,
                    expected_value=str(expected.value),
                    submitted_value=None,
                    value_matched=False,
                    page_matched=False,
                    matched=False,
                    iou=0.0,
                    verified=False,
                )
            )
            iou_values.append(0.0)
            continue

        val_ok = _values_match(expected, vf)
        page_ok = vf.page_num == expected.page_num
        iou = compute_bbox_iou(vf.bbox_norm, expected.bbox_norm) if page_ok else 0.0
        # Require meaningful overlap, preventing oversized boxes from claiming unrelated values.
        matched = val_ok and page_ok and iou >= 0.1
        if matched:
            matched_count += 1
        iou_values.append(iou)
        field_scores.append(
            FieldScore(
                field_path=field_path,
                expected_value=str(expected.value),
                submitted_value=_format_verified_value(vf),
                value_matched=val_ok,
                page_matched=page_ok,
                matched=matched,
                iou=iou,
                verified=True,
            )
        )

    expected_count = len(doc.expected_fields)
    if expected_count > 0:
        accuracy_score = round(matched_count / expected_count, 4)
    else:
        accuracy_score = 1.0 if driver_result.status == "verified" else 0.0
    mean_iou = round(sum(iou_values) / len(iou_values), 4) if iou_values else 0.0

    if session is not None and session.total_submitted_candidates > 0:
        citation_rate = round(
            session.total_verified_candidates / session.total_submitted_candidates,
            4,
        )
    else:
        citation_rate = 0.0

    cost_usd = (
        Decimal("0.000000")
        if driver_result.billing_mode == "subscription"
        else driver_result.cost_usd.quantize(Decimal("0.000001"))
    )
    tool_events = list(session.tool_events) if session is not None else []

    return DocScore(
        doc_id=doc.doc_id,
        doc_type=doc.doc_type,
        status=driver_result.status,
        attempts=session.attempts if session is not None else 0,
        refusal_count=session.refusal_count if session is not None else 0,
        expected_field_count=expected_count,
        matched_field_count=matched_count,
        accuracy_score=accuracy_score,
        verified_citation_rate=citation_rate,
        submitted_candidate_count=session.total_submitted_candidates if session else 0,
        verified_candidate_count=session.total_verified_candidates if session else 0,
        model_id=driver_result.model_id,
        mean_iou=mean_iou,
        latency_ms=driver_result.latency_ms,
        input_tokens=driver_result.input_tokens,
        output_tokens=driver_result.output_tokens,
        cost_usd=cost_usd,
        tool_call_count=len(tool_events),
        field_scores=field_scores,
        verified_fields=verified_list,
        tool_events=tool_events,
        error_detail=driver_result.error_detail,
    )


def compute_p95_latency_ms(latencies_ms: list[int]) -> float:
    """Compute nearest-rank 95th percentile latency in milliseconds."""
    if not latencies_ms:
        return 0.0
    ordered = sorted(latencies_ms)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return float(ordered[idx])


def derive_run_status(doc_scores: list[DocScore]) -> RunStatus:
    """Derive overall bench run status from document outcomes."""
    if not doc_scores:
        return "failed"
    verified_docs = sum(1 for d in doc_scores if d.status == "verified")
    if verified_docs == len(doc_scores):
        return "completed"
    if verified_docs > 0:
        return "partial"
    return "failed"


def build_runner_summary(
    *,
    run_id: UUID,
    run_key: str,
    golden_set_id: str,
    runner_name: str,
    client_version: str,
    model_id: str,
    billing_mode: BillingMode,
    requested_model_id: str | None = None,
    config_hash: str,
    started_at: datetime,
    finished_at: datetime | None,
    doc_scores: list[DocScore],
    total_wall_time_s: float,
    status_override: RunStatus | None = None,
) -> RunnerComparisonRow:
    """Aggregate per-document scores into a runner-level benchmark summary row."""
    total_docs = len(doc_scores)
    verified_docs = sum(1 for d in doc_scores if d.status == "verified")
    refused_docs = sum(1 for d in doc_scores if d.status == "refused")
    timeout_docs = sum(1 for d in doc_scores if d.status == "timeout")
    error_docs = sum(1 for d in doc_scores if d.status == "error")

    total_expected = sum(d.expected_field_count for d in doc_scores)
    total_matched = sum(d.matched_field_count for d in doc_scores)
    if total_expected > 0:
        accuracy = round(total_matched / total_expected, 4)
    elif total_docs > 0:
        accuracy = round(sum(d.accuracy_score for d in doc_scores) / total_docs, 4)
    else:
        accuracy = 0.0

    counts_available = all(
        d.submitted_candidate_count is not None and d.verified_candidate_count is not None
        for d in doc_scores
    )
    total_submitted = sum(d.submitted_candidate_count or 0 for d in doc_scores)
    total_verified = sum(d.verified_candidate_count or 0 for d in doc_scores)
    citation_rate = (
        (round(total_verified / total_submitted, 4) if total_submitted else 0.0)
        if counts_available
        else None
    )
    mean_iou = round(sum(d.mean_iou for d in doc_scores) / total_docs, 4) if total_docs > 0 else 0.0
    refusal_rate = round(refused_docs / total_docs, 4) if total_docs > 0 else 0.0
    mean_refusals = (
        round(sum(d.refusal_count for d in doc_scores) / total_docs, 4) if total_docs > 0 else 0.0
    )

    latencies = [d.latency_ms for d in doc_scores]
    avg_latency_ms = round(sum(latencies) / total_docs, 2) if total_docs > 0 else 0.0
    p95_latency_ms = compute_p95_latency_ms(latencies)

    total_input_tokens = sum(d.input_tokens for d in doc_scores)
    total_output_tokens = sum(d.output_tokens for d in doc_scores)
    total_cost_usd = (
        Decimal("0.000000")
        if billing_mode == "subscription"
        else sum((d.cost_usd for d in doc_scores), start=Decimal("0.000000"))
    )
    total_tool_calls = sum(d.tool_call_count for d in doc_scores)

    return RunnerComparisonRow(
        run_id=run_id,
        run_key=run_key,
        golden_set_id=golden_set_id,
        runner_name=runner_name,
        client_version=client_version,
        model_id=model_id,
        requested_model_id=requested_model_id,
        billing_mode=billing_mode,
        status=status_override if status_override is not None else derive_run_status(doc_scores),
        config_hash=config_hash,
        started_at=started_at,
        finished_at=finished_at,
        total_docs=total_docs,
        verified_docs=verified_docs,
        refused_docs=refused_docs,
        timeout_docs=timeout_docs,
        error_docs=error_docs,
        accuracy=accuracy,
        verified_citation_rate=citation_rate,
        mean_iou=mean_iou,
        refusal_rate=refusal_rate,
        mean_refusals_per_doc=mean_refusals,
        avg_latency_ms=avg_latency_ms,
        p95_latency_ms=p95_latency_ms,
        total_wall_time_s=round(total_wall_time_s, 3),
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        total_cost_usd=total_cost_usd,
        total_tool_calls=total_tool_calls,
        doc_scores=doc_scores,
    )


def _escape_md_cell(value: str) -> str:
    return " ".join(value.replace("\r", " ").replace("\n", " ").split()).replace("|", "\\|")


def render_comparison_markdown(summary: BenchmarkSummary) -> str:
    """Render a Markdown comparison table from a BenchmarkSummary."""
    safe_set_id = " ".join(summary.golden_set_id.replace("\r", " ").replace("\n", " ").split())
    lines = [
        f"# Benchmark Comparison ({safe_set_id})",
        "",
        f"Generated at: `{summary.generated_at.isoformat()}`",
        "",
        (
            "| Runner | Status | Client Version | Reported Model | Requested Model | "
            "Billing | Docs (V/R/T/E) | "
            "Accuracy | Verified Citation Rate | Mean IoU | Refusal Rate | "
            "Avg Latency (ms) | P95 Latency (ms) | Tokens (In/Out) | Cost (USD) |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in summary.runners:
        counts = f"{row.verified_docs}/{row.refused_docs}/{row.timeout_docs}/{row.error_docs}"
        tokens = f"{row.total_input_tokens}/{row.total_output_tokens}"
        citation = (
            f"{row.verified_citation_rate:.2%}"
            if row.verified_citation_rate is not None
            else "unavailable"
        )
        lines.append(
            f"| {_escape_md_cell(row.runner_name)} | "
            f"{_escape_md_cell(row.status)} | "
            f"{_escape_md_cell(row.client_version or '-')} | "
            f"{_escape_md_cell(row.model_id)} | "
            f"{_escape_md_cell(row.requested_model_id or 'unknown')} | "
            f"{_escape_md_cell(row.billing_mode)} | {counts} | {row.accuracy:.2%} | "
            f"{citation} | {row.mean_iou:.4f} | "
            f"{row.refusal_rate:.2%} | {row.avg_latency_ms:.1f} | "
            f"{row.p95_latency_ms:.1f} | {tokens} | ${row.total_cost_usd:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_benchmark_artifacts(
    summary: BenchmarkSummary,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write benchmark_summary.json and benchmark_comparison.md atomically to output_dir."""
    json_path = output_dir / "benchmark_summary.json"
    md_path = output_dir / "benchmark_comparison.md"
    atomic_write_text(json_path, summary.model_dump_json(indent=2) + "\n")
    atomic_write_text(md_path, render_comparison_markdown(summary))
    return json_path, md_path


def score_verified_submissions(
    docs: list[ManifestDocument],
    submissions_by_doc_id: dict[str, list[VerifiedField]],
) -> list[DocScore]:
    """Deterministically score pre-verified field submissions against manifest docs."""
    scores: list[DocScore] = []
    for doc in docs:
        fields = submissions_by_doc_id.get(doc.doc_id, [])
        snap = DocSessionSnapshot(
            doc_id=doc.doc_id,
            status="verified" if fields else "refused",
            attempts=1 if fields else 0,
            refusal_count=0,
            total_submitted_candidates=len(fields),
            total_verified_candidates=len(fields),
            verified_fields=fields,
        )
        driver_res = DriverExecutionResult(
            status="verified" if fields else "refused",
            client_version="offline_scorer",
            model_id="deterministic",
            billing_mode="subscription",
            latency_ms=0,
            session=snap,
        )
        scores.append(score_document(doc, driver_res))
    return scores
