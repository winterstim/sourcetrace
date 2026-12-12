from dataclasses import dataclass
from decimal import Decimal
from typing import Literal
from uuid import UUID, uuid4

import psycopg
import structlog

from llm_adapter.config import LLMAdapterSettings, has_database_url
from sourcetrace_platform.db import get_connection

_logger = structlog.get_logger("llm_adapter.call_log")

CallLogStatus = Literal["ok", "refused", "schema_error", "rate_limited", "error"]


@dataclass(frozen=True, slots=True)
class CallLogRecord:
    """Single attempt audit row written to llm_adapter.call_log (no prompts or keys)."""

    run_id: UUID
    caller_service: str
    idempotency_key: str | None
    attempt: int
    provider: str
    model: str
    prompt_sha256: str
    schema_name: str
    status: CallLogStatus
    input_tokens: int | None
    output_tokens: int | None
    estimated_cost_usd: Decimal | None
    latency_ms: int
    error_type: str | None = None


def write_call_log(record: CallLogRecord, settings: LLMAdapterSettings) -> None:
    """Persist a call audit record to llm_adapter.call_log when DATABASE_URL is configured.

    An audit-log failure never discards a provider result that was already paid for: it is
    logged as a warning and the call continues.
    """
    if not has_database_url(settings):
        return
    try:
        _insert_call_log(record, settings)
    except (psycopg.Error, OSError) as exc:
        _logger.warning(
            "llm_call_log_write_failed",
            run_id=str(record.run_id),
            attempt=record.attempt,
            error_type=type(exc).__name__,
        )


def _insert_call_log(record: CallLogRecord, settings: LLMAdapterSettings) -> None:

    with get_connection("llm_adapter", settings=settings) as conn:
        conn.execute(
            """
            INSERT INTO llm_adapter.call_log (
                call_id,
                run_id,
                caller_service,
                idempotency_key,
                attempt,
                provider,
                model,
                prompt_sha256,
                schema_name,
                status,
                input_tokens,
                output_tokens,
                estimated_cost_usd,
                latency_ms,
                error_type
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (idempotency_key, attempt) DO NOTHING
            """,
            (
                uuid4(),
                record.run_id,
                record.caller_service,
                record.idempotency_key,
                record.attempt,
                record.provider,
                record.model,
                record.prompt_sha256,
                record.schema_name,
                record.status,
                record.input_tokens,
                record.output_tokens,
                record.estimated_cost_usd,
                record.latency_ms,
                record.error_type,
            ),
        )
        if not conn.autocommit:
            conn.commit()
