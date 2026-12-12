import argparse
import json
import sys
from collections.abc import Sequence
from typing import get_args
from uuid import UUID, uuid4

from pydantic import BaseModel

from llm_adapter.client import call_structured
from llm_adapter.config import LLMAdapterSettings, ProviderName, has_database_url
from llm_adapter.drivers import collect_scrub_secrets
from llm_adapter.models import AdapterError, LLMRequest, Message
from sourcetrace_platform.logging import configure_logging, redact_secrets
from sourcetrace_platform.runs import track_run


class _SmokeEcho(BaseModel):
    ok: bool
    echo: str


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m llm_adapter",
        description="SourceTrace llm-adapter CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    smoke_parser = subparsers.add_parser(
        "smoke",
        help="Send a tiny structured-output smoke request to a configured provider",
    )
    smoke_parser.add_argument(
        "--provider",
        default=None,
        choices=list(get_args(ProviderName)),
        help="Wire protocol to use (default: LLM_PROVIDER)",
    )
    smoke_parser.add_argument(
        "--model",
        default=None,
        help="Model identifier (default: LLM_MODEL)",
    )
    return parser


def _run_smoke(provider: ProviderName, model: str, settings: LLMAdapterSettings) -> int:
    def _execute(run_id: UUID) -> int:
        req = LLMRequest[_SmokeEcho](
            provider=provider,
            model=model,
            messages=[
                Message(role="system", content="Respond only in JSON matching the schema."),
                Message(role="user", content="Return ok=true and echo='pong'."),
            ],
            response_schema=_SmokeEcho,
            temperature=0.0,
            max_tokens=128,
            max_retries=1,
            caller_service="llm-adapter",
            run_id=run_id,
        )
        resp = call_structured(req, settings=settings)
        summary = {
            "provider": resp.provider,
            "model": resp.model,
            "parsed": resp.parsed.model_dump(),
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "estimated_cost_usd": str(resp.usage.estimated_cost_usd),
            "latency_ms": resp.latency_ms,
            "attempts": resp.attempts,
            "prompt_sha256": resp.prompt_sha256,
        }
        print(json.dumps(summary, indent=2))
        return 0

    try:
        if has_database_url(settings):
            with track_run("llm_adapter", trigger="cli", settings=settings) as run_ctx:
                exit_code = _execute(run_ctx.run_id)
                run_ctx.set_metric("provider", provider)
                run_ctx.set_metric("model", model)
                return exit_code
        return _execute(uuid4())
    except AdapterError as exc:
        scrubbed_detail = redact_secrets(str(exc), collect_scrub_secrets(settings))
        print(json.dumps({"error": type(exc).__name__, "detail": scrubbed_detail}), file=sys.stderr)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for python -m llm_adapter."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    settings = LLMAdapterSettings()
    configure_logging("llm_adapter", settings)

    if args.command == "smoke":
        provider = args.provider or settings.llm_provider
        model = args.model or settings.llm_model
        if not model:
            parser.error("--model or LLM_MODEL is required")
        return _run_smoke(provider, model, settings)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
