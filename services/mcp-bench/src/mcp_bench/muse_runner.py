import asyncio
import json
import time
from decimal import Decimal
from typing import Literal
from uuid import UUID

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from core_verify.models import FieldCandidate, TokenCitation, ValueType
from llm_adapter import AdapterError, LLMRequest, Message
from llm_adapter.config import LLMAdapterSettings
from mcp_bench.cli_runners import build_extraction_prompt, scrub_for_log
from mcp_bench.config import MCPBenchSettings
from mcp_bench.manifest import LoadedManifest
from mcp_bench.models import DriverExecutionResult, ManifestDocument
from mcp_bench.offline import execute_offline
from mcp_bench.server import (
    BenchSession,
    handle_get_document,
    handle_get_page,
    handle_search_text,
    handle_submit_extraction,
)

DEFAULT_MUSE_MAX_TOOL_OUTPUT_CHARS = 512_000


class MuseCandidateInput(BaseModel):
    """Flat candidate schema compatible with Meta Muse structured output constraints."""

    model_config = ConfigDict(extra="forbid")

    field_path: str
    value: str | None = None
    value_type: ValueType
    currency: str | None = None
    scale_factor: int = 1
    scale_citation_page_num: int | None = None
    scale_citation_token_ids: list[str] = Field(default_factory=list)
    scale_citation_quote: str = ""
    status: Literal["extracted", "refused"] = "extracted"
    refusal_reason: str | None = None
    page_num: int | None = None
    token_ids: list[str] = Field(default_factory=list)
    source_quote: str = ""


class MuseToolStep(BaseModel):
    """Flat tool-call step schema for the in-process Meta Muse extraction loop."""

    model_config = ConfigDict(extra="forbid")

    tool_name: Literal["get_document", "get_page", "search_text", "submit_extraction"]
    doc_id: str
    page_num: int | None = None
    query: str | None = None
    fields: list[MuseCandidateInput] = Field(default_factory=list)


def _convert_muse_candidates(items: list[MuseCandidateInput]) -> list[FieldCandidate]:
    converted: list[FieldCandidate] = []
    for item in items:
        citation = (
            TokenCitation(
                page_num=item.page_num,
                token_ids=item.token_ids,
                source_quote=item.source_quote,
            )
            if item.page_num is not None and item.token_ids
            else None
        )
        scale_citation = (
            TokenCitation(
                page_num=item.scale_citation_page_num,
                token_ids=item.scale_citation_token_ids,
                source_quote=item.scale_citation_quote,
            )
            if item.scale_citation_page_num is not None and item.scale_citation_token_ids
            else None
        )
        converted.append(
            FieldCandidate(
                field_path=item.field_path,
                value=item.value,
                value_type=item.value_type,
                currency=item.currency,
                scale_factor=item.scale_factor,
                scale_citation=scale_citation,
                status=item.status,
                refusal_reason=item.refusal_reason,
                citation=citation,
            )
        )
    return converted


async def _run_muse_loop_async(
    loaded_manifest: LoadedManifest,
    doc: ManifestDocument,
    settings: MCPBenchSettings,
    model_id: str,
    run_id: UUID,
    *,
    max_tool_output_chars: int = DEFAULT_MUSE_MAX_TOOL_OUTPUT_CHARS,
) -> DriverExecutionResult:
    import mcp_bench.harness as harness_mod

    started = time.monotonic()
    deadline = started + settings.cli_timeout_s
    session = BenchSession(
        loaded_manifest=loaded_manifest,
        allowed_doc_ids=frozenset({doc.doc_id}),
        cache_dir=settings.data_dir / "extract" / "pages",
        max_refusals=settings.max_refusals,
    )
    adapter_settings = LLMAdapterSettings()
    messages: list[Message] = [
        Message(
            role="system",
            content=(
                "You are an extraction agent. Emit one JSON MuseToolStep per turn calling "
                "get_document, get_page, search_text, or submit_extraction."
            ),
        ),
        Message(role="user", content=build_extraction_prompt(doc)),
    ]

    total_in = 0
    total_out = 0
    total_cost = Decimal("0.000000")
    resolved_model = "unknown"
    reported_models: set[str] = set()
    cumulative_tool_chars = 0

    for turn in range(1, settings.max_turns + 1):
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0:
            latency_ms = max(0, round((time.monotonic() - started) * 1000))
            return DriverExecutionResult(
                status="timeout",
                client_version="llm-adapter",
                model_id=resolved_model,
                billing_mode="api",
                latency_ms=latency_ms,
                input_tokens=total_in,
                output_tokens=total_out,
                cost_usd=total_cost,
                session=session.get_snapshot(doc.doc_id),
                error_detail="Muse execution wall-clock deadline exceeded",
            )

        req = LLMRequest[MuseToolStep](
            provider="meta_muse",
            model=model_id,
            messages=messages,
            response_schema=MuseToolStep,
            temperature=0.0,
            max_tokens=4096,
            timeout_s=remaining_s,
            caller_service="mcp-bench",
            run_id=run_id,
            idempotency_key=f"mcp-bench:{run_id}:{doc.doc_id}:t{turn}",
        )
        try:
            resp = await asyncio.wait_for(
                asyncio.to_thread(harness_mod.call_structured, req, settings=adapter_settings),
                timeout=remaining_s,
            )
        except TimeoutError:
            latency_ms = max(0, round((time.monotonic() - started) * 1000))
            return DriverExecutionResult(
                status="timeout",
                client_version="llm-adapter",
                model_id=resolved_model,
                billing_mode="api",
                latency_ms=latency_ms,
                input_tokens=total_in,
                output_tokens=total_out,
                cost_usd=total_cost,
                session=session.get_snapshot(doc.doc_id),
                error_detail="Muse execution wall-clock deadline exceeded",
            )
        except AdapterError as exc:
            latency_ms = max(0, round((time.monotonic() - started) * 1000))
            return DriverExecutionResult(
                status="error",
                client_version="llm-adapter",
                model_id=resolved_model,
                billing_mode="api",
                latency_ms=latency_ms,
                input_tokens=total_in,
                output_tokens=total_out,
                cost_usd=total_cost,
                session=session.get_snapshot(doc.doc_id),
                error_detail=scrub_for_log(str(exc), settings, adapter_settings),
            )

        reported_models.add(resp.model)
        resolved_model = ", ".join(sorted(reported_models))
        total_in += resp.usage.input_tokens
        total_out += resp.usage.output_tokens
        total_cost += resp.usage.estimated_cost_usd
        step = resp.parsed

        try:
            if step.tool_name == "get_document":
                tool_out = (await handle_get_document(session, step.doc_id)).model_dump_json()
            elif step.tool_name == "get_page":
                page_num = step.page_num if step.page_num is not None else 1
                tool_out = (await handle_get_page(session, step.doc_id, page_num)).model_dump_json()
            elif step.tool_name == "search_text":
                query = step.query or ""
                tool_out = (await handle_search_text(session, step.doc_id, query)).model_dump_json()
            else:
                candidates = _convert_muse_candidates(step.fields)
                sub_res = await handle_submit_extraction(session, step.doc_id, candidates)
                tool_out = sub_res.model_dump_json()
                if sub_res.status == "accepted":
                    latency_ms = max(0, round((time.monotonic() - started) * 1000))
                    return DriverExecutionResult(
                        status="verified",
                        client_version="llm-adapter",
                        model_id=resolved_model,
                        billing_mode="api",
                        latency_ms=latency_ms,
                        input_tokens=total_in,
                        output_tokens=total_out,
                        cost_usd=total_cost,
                        session=session.get_snapshot(doc.doc_id),
                    )
                if sub_res.status == "refused_limit_reached":
                    latency_ms = max(0, round((time.monotonic() - started) * 1000))
                    return DriverExecutionResult(
                        status="refused",
                        client_version="llm-adapter",
                        model_id=resolved_model,
                        billing_mode="api",
                        latency_ms=latency_ms,
                        input_tokens=total_in,
                        output_tokens=total_out,
                        cost_usd=total_cost,
                        session=session.get_snapshot(doc.doc_id),
                        error_detail="Max submission refusals reached",
                    )
        except ToolError as exc:
            tool_out = json.dumps({"error": str(exc)})

        if cumulative_tool_chars + len(tool_out) > max_tool_output_chars:
            latency_ms = max(0, round((time.monotonic() - started) * 1000))
            return DriverExecutionResult(
                status="error",
                client_version="llm-adapter",
                model_id=resolved_model,
                billing_mode="api",
                latency_ms=latency_ms,
                input_tokens=total_in,
                output_tokens=total_out,
                cost_usd=total_cost,
                session=session.get_snapshot(doc.doc_id),
                error_detail="Cumulative tool output budget exceeded",
            )
        cumulative_tool_chars += len(tool_out)

        messages.append(Message(role="assistant", content=resp.raw_text))
        messages.append(Message(role="user", content=f"Tool result ({step.tool_name}): {tool_out}"))

    latency_ms = max(0, round((time.monotonic() - started) * 1000))
    return DriverExecutionResult(
        status="error",
        client_version="llm-adapter",
        model_id=resolved_model,
        billing_mode="api",
        latency_ms=latency_ms,
        input_tokens=total_in,
        output_tokens=total_out,
        cost_usd=total_cost,
        session=session.get_snapshot(doc.doc_id),
        error_detail="Turn limit reached without verified submission",
    )


def execute_muse_doc(
    loaded_manifest: LoadedManifest,
    doc: ManifestDocument,
    settings: MCPBenchSettings,
    model: str | None,
    offline: bool,
    run_id: UUID,
    *,
    runner_name: str = "muse_api",
    default_model: str = "meta-muse",
) -> DriverExecutionResult:
    """Execute a document extraction via the in-process Meta Muse tool loop or offline mode."""
    chosen_model = model or settings.muse_model or default_model
    if offline:
        return execute_offline(
            loaded_manifest,
            doc,
            settings,
            runner_name,
            "api",
            chosen_model,
        )
    return asyncio.run(_run_muse_loop_async(loaded_manifest, doc, settings, chosen_model, run_id))
