from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

from llm_adapter import call_structured as call_structured
from mcp_bench.cli_runners import (
    DEFAULT_MAX_SUBPROCESS_OUTPUT_BYTES as DEFAULT_MAX_SUBPROCESS_OUTPUT_BYTES,
)
from mcp_bench.cli_runners import (
    HarnessPreflightError as HarnessPreflightError,
)
from mcp_bench.cli_runners import (
    ParsedCliOutput as ParsedCliOutput,
)
from mcp_bench.cli_runners import (
    SubprocessOutcome as SubprocessOutcome,
)
from mcp_bench.cli_runners import (
    _execute_cli_doc as _execute_cli_doc,
)
from mcp_bench.cli_runners import (
    _scrub_for_log as _scrub_for_log,
)
from mcp_bench.cli_runners import (
    build_claude_invocation as build_claude_invocation,
)
from mcp_bench.cli_runners import (
    build_codex_invocation as build_codex_invocation,
)
from mcp_bench.cli_runners import (
    build_extraction_prompt as build_extraction_prompt,
)
from mcp_bench.cli_runners import (
    build_gemini_invocation as build_gemini_invocation,
)
from mcp_bench.cli_runners import (
    build_isolated_env as build_isolated_env,
)
from mcp_bench.cli_runners import (
    execute_claude_doc,
    execute_codex_doc,
    execute_gemini_doc,
)
from mcp_bench.cli_runners import (
    parse_claude_output as parse_claude_output,
)
from mcp_bench.cli_runners import (
    parse_codex_output as parse_codex_output,
)
from mcp_bench.cli_runners import (
    parse_gemini_output as parse_gemini_output,
)
from mcp_bench.cli_runners import (
    probe_cli_version as probe_cli_version,
)
from mcp_bench.cli_runners import (
    run_isolated_subprocess as run_isolated_subprocess,
)
from mcp_bench.cli_runners import (
    scrub_for_log as scrub_for_log,
)
from mcp_bench.config import MCPBenchSettings
from mcp_bench.manifest import LoadedManifest
from mcp_bench.models import BillingMode, DriverExecutionResult, ManifestDocument
from mcp_bench.muse_runner import (
    DEFAULT_MUSE_MAX_TOOL_OUTPUT_CHARS as DEFAULT_MUSE_MAX_TOOL_OUTPUT_CHARS,
)
from mcp_bench.muse_runner import (
    MuseCandidateInput as MuseCandidateInput,
)
from mcp_bench.muse_runner import (
    MuseToolStep as MuseToolStep,
)
from mcp_bench.muse_runner import (
    _run_muse_loop_async as _run_muse_loop_async,
)
from mcp_bench.muse_runner import (
    execute_muse_doc,
)
from mcp_bench.offline import _find_tokens_for_expected as _find_tokens_for_expected


class HarnessError(RuntimeError):
    """Base error raised by benchmark harness execution."""


@dataclass(frozen=True, slots=True)
class RunnerDriverSpec:
    """Registered benchmark runner definition."""

    runner_name: str
    billing_mode: BillingMode
    default_model: str
    execute_doc: Callable[
        [LoadedManifest, ManifestDocument, MCPBenchSettings, str | None, bool, UUID],
        DriverExecutionResult,
    ]
    probe_version: Callable[[MCPBenchSettings], str]
    binary_name: str | None = None


_DRIVER_REGISTRY: dict[str, RunnerDriverSpec] = {}
_RUNNER_ALIASES: dict[str, str] = {}


def register_driver(
    spec: RunnerDriverSpec,
    *,
    aliases: tuple[str, ...] = (),
) -> None:
    """Register a benchmark driver and optional CLI name aliases."""
    _DRIVER_REGISTRY[spec.runner_name] = spec
    _RUNNER_ALIASES[spec.runner_name] = spec.runner_name
    for alias in aliases:
        _RUNNER_ALIASES[alias] = spec.runner_name


def normalize_runner_name(name: str) -> str:
    """Resolve a CLI alias or canonical runner name to its registered runner_name."""
    key = name.strip().lower()
    if key not in _RUNNER_ALIASES:
        supported = ", ".join(sorted(_DRIVER_REGISTRY))
        raise HarnessError(f"Unknown runner {name!r}; supported runners: {supported}")
    return _RUNNER_ALIASES[key]


def get_driver(name: str) -> RunnerDriverSpec:
    """Look up a registered driver spec by canonical name or alias."""
    canonical = normalize_runner_name(name)
    return _DRIVER_REGISTRY[canonical]


def list_drivers() -> tuple[str, ...]:
    """Return sorted canonical runner names currently registered."""
    return tuple(sorted(_DRIVER_REGISTRY))


def _register_cli_driver(
    *,
    runner_name: str,
    binary_name: str,
    default_model: str,
    executor: Callable[..., DriverExecutionResult],
    aliases: tuple[str, ...],
) -> None:
    def _probe(settings: MCPBenchSettings) -> str:
        return probe_cli_version(binary_name, settings)

    def _exec(
        loaded_manifest: LoadedManifest,
        doc: ManifestDocument,
        settings: MCPBenchSettings,
        model: str | None,
        offline: bool,
        _run_id: UUID,
    ) -> DriverExecutionResult:
        return executor(
            loaded_manifest,
            doc,
            settings,
            model,
            offline,
            runner_name=runner_name,
            binary_name=binary_name,
            default_model=default_model,
        )

    register_driver(
        RunnerDriverSpec(
            runner_name=runner_name,
            billing_mode="subscription",
            default_model=default_model,
            binary_name=binary_name,
            probe_version=_probe,
            execute_doc=_exec,
        ),
        aliases=aliases,
    )


_register_cli_driver(
    runner_name="claude_cli",
    binary_name="claude",
    default_model="claude-sonnet",
    executor=execute_claude_doc,
    aliases=("claude",),
)
_register_cli_driver(
    runner_name="codex_cli",
    binary_name="codex",
    default_model="o3",
    executor=execute_codex_doc,
    aliases=("codex",),
)
_register_cli_driver(
    runner_name="gemini_cli",
    binary_name="gemini",
    default_model="gemini-2.5-pro",
    executor=execute_gemini_doc,
    aliases=("gemini",),
)

register_driver(
    RunnerDriverSpec(
        runner_name="muse_api",
        billing_mode="api",
        default_model="meta-muse",
        binary_name=None,
        probe_version=lambda _s: "llm-adapter",
        execute_doc=lambda m, d, s, mod, off, rid: execute_muse_doc(
            m,
            d,
            s,
            mod,
            off,
            rid,
            runner_name="muse_api",
            default_model="meta-muse",
        ),
    ),
    aliases=("muse", "meta_muse"),
)
