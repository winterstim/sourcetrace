import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import psycopg
from pydantic import TypeAdapter

from core_verify.models import VerifiedField
from mcp_bench.config import MCPBenchSettings
from mcp_bench.manifest import LoadedManifest
from mcp_bench.models import (
    BenchmarkSummary,
    BillingMode,
    DocResultStatus,
    DocScore,
    FieldScore,
    RunnerComparisonRow,
    RunStatus,
    ToolEventRecord,
)
from mcp_bench.scorer import build_runner_summary
from sourcetrace_platform.db import get_connection

_VERIFIED_LIST_ADAPTER = TypeAdapter(list[VerifiedField])
_FIELD_SCORE_LIST_ADAPTER = TypeAdapter(list[FieldScore])


@dataclass(frozen=True, slots=True)
class _ParsedExtractedPayload:
    doc_type: str | None
    expected_field_count: int | None
    matched_field_count: int | None
    submitted_candidate_count: int | None
    verified_candidate_count: int | None
    model_id: str | None
    requested_model_id: str | None
    verified_fields: list[VerifiedField]
    field_scores: list[FieldScore]
    field_scores_present: bool


def compute_run_key(
    golden_set_id: str,
    runner_name: str,
    model_id: str,
    config_hash: str,
) -> str:
    """Build the deterministic unique run_key for rerun idempotency."""
    return f"{golden_set_id}:{runner_name}:{model_id}:{config_hash}"


def upsert_bench_run(
    *,
    run_id: UUID,
    run_key: str,
    golden_set_id: str,
    runner_name: str,
    client_version: str,
    model_id: str,
    billing_mode: BillingMode,
    config_hash: str,
    started_at: datetime,
    settings: MCPBenchSettings,
) -> tuple[UUID, datetime]:
    """Insert or resume a bench_runs record keyed by run_key and return (run_id, started_at)."""
    with get_connection("mcp_bench", settings=settings) as conn, conn.transaction():
        row = conn.execute(
            """
            INSERT INTO mcp_bench.bench_runs (
                run_id, run_key, golden_set_id, runner_name, client_version,
                model_id, billing_mode, status, config_hash, started_at, finished_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, 'running', %s, %s, NULL)
            ON CONFLICT (run_key) DO UPDATE
                SET client_version = EXCLUDED.client_version,
                    status = 'running',
                    finished_at = NULL
            RETURNING run_id, started_at
            """,
            (
                run_id,
                run_key,
                golden_set_id,
                runner_name,
                client_version,
                model_id,
                billing_mode,
                config_hash,
                started_at,
            ),
        ).fetchone()
    assert row is not None
    raw_id, db_started_at = row[0], row[1]
    resolved_id = raw_id if isinstance(raw_id, UUID) else UUID(str(raw_id))
    assert isinstance(db_started_at, datetime)
    return resolved_id, db_started_at


def _load_tool_events_by_run_and_doc(
    conn: psycopg.Connection[Any],
    run_ids: Sequence[UUID],
) -> dict[tuple[UUID, str], list[ToolEventRecord]]:
    if not run_ids:
        return {}
    rows = conn.execute(
        """
        SELECT run_id, TRIM(doc_id), seq, tool_name, accepted, reason_code, duration_ms
        FROM mcp_bench.tool_events
        WHERE run_id = ANY(%s)
        ORDER BY run_id, doc_id, seq
        """,
        (list(run_ids),),
    ).fetchall()
    grouped: dict[tuple[UUID, str], list[ToolEventRecord]] = {}
    for raw_run_id, doc_id, seq, tool_name, accepted, reason_code, duration_ms in rows:
        rid = raw_run_id if isinstance(raw_run_id, UUID) else UUID(str(raw_run_id))
        grouped.setdefault((rid, str(doc_id)), []).append(
            ToolEventRecord(
                seq=int(seq),
                tool_name=str(tool_name),
                accepted=bool(accepted) if accepted is not None else None,
                reason_code=str(reason_code) if reason_code is not None else None,
                duration_ms=int(duration_ms),
            )
        )
    return grouped


def _query_bench_run_rows(
    conn: psycopg.Connection[Any],
    golden_set_id: str | None,
) -> list[tuple[Any, ...]]:
    if golden_set_id:
        return conn.execute(
            """
            SELECT run_id, run_key, golden_set_id, runner_name, client_version,
                   model_id, billing_mode, status, config_hash, started_at, finished_at
            FROM mcp_bench.bench_runs
            WHERE golden_set_id = %s
            ORDER BY started_at ASC
            """,
            (golden_set_id,),
        ).fetchall()
    return conn.execute(
        """
        SELECT run_id, run_key, golden_set_id, runner_name, client_version,
               model_id, billing_mode, status, config_hash, started_at, finished_at
        FROM mcp_bench.bench_runs
        ORDER BY started_at ASC
        """
    ).fetchall()


def _query_doc_result_rows(
    conn: psycopg.Connection[Any],
    run_ids: Sequence[UUID],
    *,
    status_filter: DocResultStatus | None = None,
) -> list[tuple[Any, ...]]:
    if not run_ids:
        return []
    if status_filter is not None:
        return conn.execute(
            """
            SELECT run_id, TRIM(doc_id), status, attempts, refusal_count, accuracy_score,
                   verified_citation_rate, mean_iou, latency_ms, input_tokens,
                   output_tokens, cost_usd, extracted_json, error_detail
            FROM mcp_bench.doc_results
            WHERE run_id = ANY(%s) AND status = %s
            ORDER BY run_id, doc_id ASC
            """,
            (list(run_ids), status_filter),
        ).fetchall()
    return conn.execute(
        """
        SELECT run_id, TRIM(doc_id), status, attempts, refusal_count, accuracy_score,
               verified_citation_rate, mean_iou, latency_ms, input_tokens,
               output_tokens, cost_usd, extracted_json, error_detail
        FROM mcp_bench.doc_results
        WHERE run_id = ANY(%s)
        ORDER BY run_id, doc_id ASC
        """,
        (list(run_ids),),
    ).fetchall()


def _parse_extracted_payload(raw_json: object) -> _ParsedExtractedPayload:
    if isinstance(raw_json, str):
        payload = json.loads(raw_json)
    elif isinstance(raw_json, dict):
        payload = raw_json
    else:
        return _ParsedExtractedPayload(None, None, None, None, None, None, None, [], [], False)

    if not isinstance(payload, dict):
        return _ParsedExtractedPayload(None, None, None, None, None, None, None, [], [], False)

    raw_doc_type = payload.get("doc_type")
    doc_type = str(raw_doc_type) if isinstance(raw_doc_type, str) and raw_doc_type else None

    raw_expected = payload.get("expected_field_count")
    expected_count = (
        int(raw_expected)
        if isinstance(raw_expected, int) and not isinstance(raw_expected, bool)
        else None
    )
    raw_matched = payload.get("matched_field_count")
    matched_count = (
        int(raw_matched)
        if isinstance(raw_matched, int) and not isinstance(raw_matched, bool)
        else None
    )

    raw_fields = payload.get("verified_fields")
    verified_fields = (
        _VERIFIED_LIST_ADAPTER.validate_python(raw_fields) if isinstance(raw_fields, list) else []
    )
    raw_scores = payload.get("field_scores")
    field_scores = (
        _FIELD_SCORE_LIST_ADAPTER.validate_python(raw_scores)
        if isinstance(raw_scores, list)
        else []
    )
    return _ParsedExtractedPayload(
        doc_type=doc_type,
        expected_field_count=expected_count,
        matched_field_count=matched_count,
        submitted_candidate_count=payload.get("submitted_candidate_count"),
        verified_candidate_count=payload.get("verified_candidate_count"),
        model_id=payload.get("model_id"),
        requested_model_id=payload.get("requested_model_id"),
        verified_fields=verified_fields,
        field_scores=field_scores,
        field_scores_present=isinstance(raw_scores, list),
    )


def _parse_extracted_fields(raw_json: object) -> list[VerifiedField]:
    return _parse_extracted_payload(raw_json).verified_fields


def _row_to_doc_score(
    row: tuple[Any, ...],
    *,
    events: list[ToolEventRecord],
) -> DocScore:
    (
        _raw_run_id,
        raw_doc_id,
        status,
        attempts,
        refusal_count,
        accuracy_score,
        verified_citation_rate,
        mean_iou,
        latency_ms,
        input_tokens,
        output_tokens,
        cost_usd,
        extracted_json,
        error_detail,
    ) = row
    doc_id = str(raw_doc_id)
    parsed = _parse_extracted_payload(extracted_json)

    doc_type = parsed.doc_type or "unknown"
    acc = float(accuracy_score) if accuracy_score is not None else 0.0

    if (
        parsed.expected_field_count is not None
        and parsed.matched_field_count is not None
        and 0 <= parsed.matched_field_count <= parsed.expected_field_count
    ):
        expected_count = parsed.expected_field_count
        matched_count = parsed.matched_field_count
    elif parsed.field_scores_present:
        expected_count = len(parsed.field_scores)
        matched_count = sum(1 for fs in parsed.field_scores if fs.matched)
    else:
        raise ValueError(f"Persisted benchmark result lacks valid field counts for {doc_id}")

    doc_status: DocResultStatus = (
        status if status in ("verified", "refused", "timeout", "error") else "error"
    )
    return DocScore(
        doc_id=doc_id,
        doc_type=doc_type,
        status=doc_status,
        attempts=int(attempts),
        refusal_count=int(refusal_count),
        expected_field_count=expected_count,
        matched_field_count=matched_count,
        accuracy_score=acc,
        verified_citation_rate=(
            float(verified_citation_rate) if verified_citation_rate is not None else 0.0
        ),
        submitted_candidate_count=parsed.submitted_candidate_count,
        verified_candidate_count=parsed.verified_candidate_count,
        model_id=parsed.model_id,
        requested_model_id=parsed.requested_model_id,
        mean_iou=float(mean_iou) if mean_iou is not None else 0.0,
        latency_ms=int(latency_ms),
        input_tokens=int(input_tokens),
        output_tokens=int(output_tokens),
        cost_usd=Decimal(str(cost_usd)),
        tool_call_count=len(events),
        field_scores=parsed.field_scores,
        verified_fields=parsed.verified_fields,
        tool_events=events,
        error_detail=str(error_detail) if error_detail is not None else None,
    )


def load_verified_doc_scores(
    run_id: UUID,
    loaded_manifest: LoadedManifest,
    settings: MCPBenchSettings,
) -> dict[str, DocScore]:
    """Load already-verified doc_results for run_id so reruns skip completed docs."""
    with get_connection("mcp_bench", settings=settings) as conn:
        rows = _query_doc_result_rows(conn, [run_id], status_filter="verified")
        events_by_run_doc = _load_tool_events_by_run_and_doc(conn, [run_id])

    verified: dict[str, DocScore] = {}
    for row in rows:
        doc_id = str(row[1])
        events = events_by_run_doc.get((run_id, doc_id), [])
        verified[doc_id] = _row_to_doc_score(
            row,
            events=events,
        )
    return verified


def save_doc_result(
    run_id: UUID,
    doc_score: DocScore,
    settings: MCPBenchSettings,
) -> None:
    """Replace any prior doc_results and tool_events for (run_id, doc_id) transactionally."""
    extracted_payload = json.dumps(
        {
            "doc_type": doc_score.doc_type,
            "expected_field_count": doc_score.expected_field_count,
            "matched_field_count": doc_score.matched_field_count,
            "submitted_candidate_count": doc_score.submitted_candidate_count,
            "verified_candidate_count": doc_score.verified_candidate_count,
            "model_id": doc_score.model_id,
            "requested_model_id": doc_score.requested_model_id,
            "verified_fields": [vf.model_dump(mode="json") for vf in doc_score.verified_fields],
            "field_scores": [fs.model_dump(mode="json") for fs in doc_score.field_scores],
        }
    )
    with get_connection("mcp_bench", settings=settings) as conn, conn.transaction():
        conn.execute(
            "DELETE FROM mcp_bench.tool_events WHERE run_id = %s AND doc_id = %s",
            (run_id, doc_score.doc_id),
        )
        conn.execute(
            "DELETE FROM mcp_bench.doc_results WHERE run_id = %s AND doc_id = %s",
            (run_id, doc_score.doc_id),
        )
        conn.execute(
            """
            INSERT INTO mcp_bench.doc_results (
                result_id, run_id, doc_id, status, attempts, refusal_count,
                accuracy_score, verified_citation_rate, mean_iou, latency_ms,
                input_tokens, output_tokens, cost_usd, extracted_json, error_detail
            )
            VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s, %s::jsonb, %s
            )
            """,
            (
                uuid4(),
                run_id,
                doc_score.doc_id,
                doc_score.status,
                doc_score.attempts,
                doc_score.refusal_count,
                Decimal(str(doc_score.accuracy_score)),
                Decimal(str(doc_score.verified_citation_rate)),
                Decimal(str(doc_score.mean_iou)),
                doc_score.latency_ms,
                doc_score.input_tokens,
                doc_score.output_tokens,
                doc_score.cost_usd,
                extracted_payload,
                doc_score.error_detail,
            ),
        )
        for ev in doc_score.tool_events:
            conn.execute(
                """
                INSERT INTO mcp_bench.tool_events (
                    event_id, run_id, doc_id, seq, tool_name, accepted, reason_code, duration_ms
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    uuid4(),
                    run_id,
                    doc_score.doc_id,
                    ev.seq,
                    ev.tool_name,
                    ev.accepted,
                    ev.reason_code,
                    ev.duration_ms,
                ),
            )


def finish_bench_run(
    run_id: UUID,
    status: RunStatus,
    finished_at: datetime,
    settings: MCPBenchSettings,
    model_id: str | None = None,
) -> None:
    """Update final status and completion timestamp on mcp_bench.bench_runs."""
    with get_connection("mcp_bench", settings=settings) as conn, conn.transaction():
        conn.execute(
            """
            UPDATE mcp_bench.bench_runs
            SET status = %s, finished_at = %s, model_id = COALESCE(%s, model_id)
            WHERE run_id = %s
            """,
            (status, finished_at, model_id, run_id),
        )


def load_benchmark_summary(
    settings: MCPBenchSettings,
    *,
    loaded_manifest: LoadedManifest | None = None,
    golden_set_id: str | None = None,
) -> BenchmarkSummary:
    """Load persisted benchmark runs and document results from Postgres into a BenchmarkSummary."""
    with get_connection("mcp_bench", settings=settings) as conn:
        run_rows = _query_bench_run_rows(conn, golden_set_id)
        run_ids = [
            raw_id if isinstance(raw_id, UUID) else UUID(str(raw_id))
            for raw_id in (row[0] for row in run_rows)
        ]
        all_doc_rows = _query_doc_result_rows(conn, run_ids)
        events_by_run_doc = _load_tool_events_by_run_and_doc(conn, run_ids)

    doc_rows_by_run: dict[UUID, list[tuple[Any, ...]]] = {}
    for doc_row in all_doc_rows:
        rid = doc_row[0] if isinstance(doc_row[0], UUID) else UUID(str(doc_row[0]))
        doc_rows_by_run.setdefault(rid, []).append(doc_row)

    runner_rows: list[RunnerComparisonRow] = []
    resolved_set_id = golden_set_id or "v1.0"

    for (
        raw_run_id,
        run_key,
        row_set_id,
        runner_name,
        client_version,
        _model_id,
        billing_mode,
        status,
        config_hash,
        started_at,
        finished_at,
    ) in run_rows:
        run_id = raw_run_id if isinstance(raw_run_id, UUID) else UUID(str(raw_run_id))
        resolved_set_id = str(row_set_id)
        doc_scores: list[DocScore] = []
        for doc_row in doc_rows_by_run.get(run_id, []):
            doc_id = str(doc_row[1])
            events = events_by_run_doc.get((run_id, doc_id), [])
            doc_scores.append(
                _row_to_doc_score(
                    doc_row,
                    events=events,
                )
            )

        wall_s = (
            max(0.0, (finished_at - started_at).total_seconds())
            if finished_at is not None
            else sum(d.latency_ms for d in doc_scores) / 1000.0
        )
        runner_rows.append(
            build_runner_summary(
                run_id=run_id,
                run_key=str(run_key),
                golden_set_id=str(row_set_id),
                runner_name=str(runner_name),
                client_version=str(client_version),
                model_id=", ".join(sorted({d.model_id for d in doc_scores if d.model_id}))
                or "unknown",
                billing_mode=billing_mode,
                requested_model_id=next(
                    (d.requested_model_id for d in doc_scores if d.requested_model_id), None
                ),
                config_hash=str(config_hash),
                started_at=started_at,
                finished_at=finished_at,
                doc_scores=doc_scores,
                total_wall_time_s=wall_s,
                status_override=status,
            )
        )

    return BenchmarkSummary(
        golden_set_id=resolved_set_id,
        generated_at=datetime.now(UTC),
        runners=runner_rows,
    )
