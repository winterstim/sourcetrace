import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import IO

from pydantic import ValidationError

from llm_adapter.config import LLMAdapterSettings
from mcp_bench.config import MCPBenchSettings
from mcp_bench.files import FileSizeLimitError, read_bounded_text
from mcp_bench.manifest import LoadedManifest
from mcp_bench.models import (
    BillingMode,
    DocResultStatus,
    DocSessionSnapshot,
    DriverExecutionResult,
    ManifestDocument,
)
from mcp_bench.offline import execute_offline
from sourcetrace_platform.config import collect_secret_values
from sourcetrace_platform.logging import redact_secrets

DEFAULT_MAX_SUBPROCESS_OUTPUT_BYTES = 10 * 1024 * 1024

_ALLOWLISTED_ENV_KEYS = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR")
_SENSITIVE_ENV_KEYS = frozenset({"DATABASE_URL", "ADMIN_DATABASE_URL", "LLM_BASE_URL"})
_SENSITIVE_ENV_SUFFIX = "_API_KEY"


def _is_sensitive_env_key(key: str) -> bool:
    """Return True for env vars that must never reach a child process or a log line."""
    return key in _SENSITIVE_ENV_KEYS or key.endswith(_SENSITIVE_ENV_SUFFIX)


_GEMINI_DISABLED_BUILTIN_TOOLS = (
    "run_shell_command",
    "read_file",
    "write_file",
    "replace",
    "list_directory",
    "glob",
    "grep_search",
    "read_many_files",
    "google_web_search",
    "web_fetch",
    "write_todos",
    "activate_skill",
    "ask_user",
    "enter_plan_mode",
    "exit_plan_mode",
    "get_internal_docs",
    "read_mcp_resource",
    "list_mcp_resources",
)
_GEMINI_ALLOWED_MCP_TOOLS = (
    "mcp_mcp_bench_get_document",
    "mcp_mcp_bench_get_page",
    "mcp_mcp_bench_search_text",
    "mcp_mcp_bench_submit_extraction",
)


class HarnessPreflightError(RuntimeError):
    """Raised when a required CLI binary or configuration fails pre-flight checks."""


class SessionStateError(Exception):
    """Raised when a document's MCP session state file is oversized or malformed."""


# Failures scoped to one document's execution. They are recorded as that document's error
# instead of aborting the benchmark. Any other exception is a bug and must propagate.
DOC_EXECUTION_ERRORS: tuple[type[Exception], ...] = (
    HarnessPreflightError,
    OSError,
    SessionStateError,
)


@dataclass(frozen=True, slots=True)
class SubprocessOutcome:
    """Captured result from an isolated subprocess invocation."""

    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: int


@dataclass(frozen=True, slots=True)
class ParsedCliOutput:
    """Normalized metrics and status extracted from a CLI JSON/JSONL response."""

    ok: bool
    model_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    final_text: str = ""
    error_detail: str | None = None


def build_isolated_env(
    extra_env: Mapping[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct a minimal allowlisted subprocess environment free of API keys and DB secrets."""
    source = os.environ if base_env is None else base_env
    isolated: dict[str, str] = {}
    for key in _ALLOWLISTED_ENV_KEYS:
        value = source.get(key)
        if value is not None:
            isolated[key] = value
    if extra_env:
        for key, value in extra_env.items():
            if not _is_sensitive_env_key(key):
                isolated[key] = value
    return isolated


def build_extraction_prompt(doc: ManifestDocument) -> str:
    """Build a domain-free extraction prompt derived strictly from manifest field specs."""
    field_lines = []
    for field_path, spec in doc.expected_fields.items():
        currency_hint = f", currency={spec.currency}" if spec.currency else ""
        field_lines.append(f"- {field_path} (value_type={spec.value_type}{currency_hint})")
    fields_block = "\n".join(field_lines) if field_lines else "- (all key document fields)"

    return (
        f"Extract the target fields for document doc_id={doc.doc_id} "
        f"(doc_type={doc.doc_type}, locale_hint={doc.locale_hint}).\n"
        "Use only the MCP tools `get_document`, `get_page`, `search_text`, and "
        "`submit_extraction`.\n"
        "For every extracted field, cite exact page_num, token_ids returned by get_page, "
        "and source_quote.\n"
        "Target fields:\n"
        f"{fields_block}\n"
        "If submit_extraction returns status='refused', inspect the failure reason_code and "
        "detail and resubmit corrected fields."
    )


def scrub_for_log(
    text: str,
    settings: MCPBenchSettings,
    adapter_settings: LLMAdapterSettings | None = None,
) -> str:
    """Redact settings secrets, adapter secrets, and sensitive env vars from diagnostic text."""
    secrets: list[str] = list(collect_secret_values(settings))
    resolved_adapter = adapter_settings
    if resolved_adapter is None:
        with contextlib.suppress(ValueError):
            resolved_adapter = LLMAdapterSettings()
    if resolved_adapter is not None:
        secrets.extend(collect_secret_values(resolved_adapter))
    for key, raw in os.environ.items():
        val = raw.strip()
        if val and _is_sensitive_env_key(key):
            secrets.append(val)
    return redact_secrets(text, tuple(secrets))


def _scrub_for_log(
    text: str,
    settings: MCPBenchSettings,
    adapter_settings: LLMAdapterSettings | None = None,
) -> str:
    return scrub_for_log(text, settings, adapter_settings)


def _drain_stream(stream: IO[bytes] | None, max_bytes: int) -> tuple[bytes, bool]:
    if stream is None:
        return b"", False
    buf = bytearray()
    truncated = False
    try:
        # A pipe that breaks mid-read just ends the read; the bytes already read are kept.
        with contextlib.suppress(OSError):
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                remaining = max(0, max_bytes - len(buf))
                if remaining > 0:
                    buf.extend(chunk[:remaining])
                if len(chunk) > remaining:
                    truncated = True
    finally:
        with contextlib.suppress(OSError):
            stream.close()
    return bytes(buf), truncated


def _decode_stream(data: bytes, truncated: bool, max_bytes: int) -> str:
    text = data.decode("utf-8", errors="replace")
    if truncated:
        return f"{text}\n...[truncated at {max_bytes} bytes]"
    return text


def run_isolated_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_s: float,
    max_output_bytes: int = DEFAULT_MAX_SUBPROCESS_OUTPUT_BYTES,
) -> SubprocessOutcome:
    """Execute a subprocess in a new process group with isolated cwd, env, and bounded output."""
    started = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=dict(env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
        start_new_session=True,
    )
    out_holder: list[tuple[bytes, bool]] = []
    err_holder: list[tuple[bytes, bool]] = []
    t_out = threading.Thread(
        target=lambda: out_holder.append(_drain_stream(proc.stdout, max_output_bytes)),
        daemon=True,
    )
    t_err = threading.Thread(
        target=lambda: err_holder.append(_drain_stream(proc.stderr, max_output_bytes)),
        daemon=True,
    )
    t_out.start()
    t_err.start()

    timed_out = False
    returncode: int | None = None
    try:
        returncode = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5.0)

    # The leader may exit while descendants still hold pipes or continue running.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)

    t_out.join(timeout=2.0)
    t_err.join(timeout=2.0)
    out_bytes, out_trunc = out_holder[0] if out_holder else (b"", False)
    err_bytes, err_trunc = err_holder[0] if err_holder else (b"", False)
    duration_ms = max(0, round((time.monotonic() - started) * 1000))
    return SubprocessOutcome(
        returncode=None if timed_out else returncode,
        stdout=_decode_stream(out_bytes, out_trunc, max_output_bytes),
        stderr=_decode_stream(err_bytes, err_trunc, max_output_bytes),
        timed_out=timed_out,
        duration_ms=duration_ms,
    )


def probe_cli_version(
    binary: str,
    settings: MCPBenchSettings,
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., SubprocessOutcome] = run_isolated_subprocess,
) -> str:
    """Check that a CLI binary exists on PATH and capture its --version string."""
    resolved = which_fn(binary)
    if not resolved:
        raise HarnessPreflightError(f"CLI binary not found on PATH: {binary}")

    with tempfile.TemporaryDirectory(prefix="mcp_bench_probe_") as tmp_dir:
        outcome = run_fn(
            [resolved, "--version"],
            cwd=Path(tmp_dir),
            env=build_isolated_env(),
            timeout_s=min(15.0, settings.cli_timeout_s),
        )
    if outcome.timed_out:
        raise HarnessPreflightError(f"{binary} --version timed out")
    if outcome.returncode != 0:
        detail = scrub_for_log(outcome.stderr.strip() or outcome.stdout.strip(), settings)
        raise HarnessPreflightError(
            f"{binary} --version failed with exit code {outcome.returncode}: {detail}"
        )
    version_line = outcome.stdout.strip().splitlines()[0] if outcome.stdout.strip() else "unknown"
    return version_line[:120]


def _serve_cli_args(
    manifest_path: Path,
    doc_id: str,
    state_file: Path,
    *,
    max_refusals: int = 3,
    cache_dir: Path | None = None,
) -> list[str]:
    args = [
        "-m",
        "mcp_bench",
        "serve",
        "--manifest",
        str(manifest_path),
        "--doc-id",
        doc_id,
        "--state-file",
        str(state_file),
        "--max-refusals",
        str(max_refusals),
    ]
    if cache_dir is not None:
        args.extend(["--cache-dir", str(cache_dir)])
    return args


def build_claude_invocation(
    *,
    prompt: str,
    mcp_config_path: Path,
    manifest_path: Path,
    doc_id: str,
    state_file: Path,
    model: str | None,
    max_turns: int,
    max_refusals: int = 3,
    cache_dir: Path | None = None,
    python_executable: str | None = None,
) -> list[str]:
    """Write an isolated MCP config JSON for Claude Code and return the CLI argument list."""
    py_exe = python_executable or sys.executable
    config_payload = {
        "mcpServers": {
            "mcp_bench": {
                "command": py_exe,
                "args": _serve_cli_args(
                    manifest_path,
                    doc_id,
                    state_file,
                    max_refusals=max_refusals,
                    cache_dir=cache_dir,
                ),
            }
        }
    }
    mcp_config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    cmd = [
        "claude",
        "-p",
        prompt,
        "--mcp-config",
        str(mcp_config_path),
        "--strict-mcp-config",
        "--tools",
        "",
        "--permission-mode",
        "bypassPermissions",
        "--no-session-persistence",
        "--output-format",
        "json",
        "--max-turns",
        str(max_turns),
    ]
    if model:
        cmd.extend(["--model", model])
    return cmd


def _extract_json_objects(raw_text: str) -> list[dict[str, object]]:
    stripped = raw_text.strip()
    if not stripped:
        return []
    # Output that is not one JSON document falls through to the line-by-line reading below.
    with contextlib.suppress(json.JSONDecodeError):
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]

    items: list[dict[str, object]] = []
    for line in stripped.splitlines():
        candidate = line.strip()
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            items.append(obj)
    return items


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return max(0, int(value))
    return 0


def parse_claude_output(stdout: str, returncode: int | None) -> ParsedCliOutput:
    """Parse Claude Code JSON output, rejecting runs with mcp_server_errors or failed exit."""
    objs = _extract_json_objects(stdout)
    mcp_errors: list[object] = []
    input_tokens = 0
    output_tokens = 0
    model_id: str | None = None
    final_text = ""

    for obj in objs:
        errs = obj.get("mcp_server_errors")
        if isinstance(errs, list) and errs:
            mcp_errors.extend(errs)
        if errs and not isinstance(errs, list):
            mcp_errors.append(errs)

        usage = obj.get("usage")
        if isinstance(usage, dict):
            input_tokens = max(input_tokens, _as_int(usage.get("input_tokens")))
            output_tokens = max(output_tokens, _as_int(usage.get("output_tokens")))

        model_usage = obj.get("modelUsage")
        if isinstance(model_usage, dict) and model_usage:
            model_id = ", ".join(sorted(str(key) for key in model_usage))
        elif isinstance(obj.get("model"), str):
            model_id = str(obj["model"])

        if isinstance(obj.get("result"), str):
            final_text = str(obj["result"])

    if mcp_errors:
        return ParsedCliOutput(
            ok=False,
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            final_text=final_text,
            error_detail=f"Claude MCP init reported mcp_server_errors: {mcp_errors}",
        )
    if returncode != 0:
        return ParsedCliOutput(
            ok=False,
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            final_text=final_text,
            error_detail=f"claude exited with code {returncode}",
        )
    return ParsedCliOutput(
        ok=True,
        model_id=model_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        final_text=final_text,
    )


def _toml_quote(value: str) -> str:
    return json.dumps(value)


def build_codex_invocation(
    *,
    prompt: str,
    codex_home: Path,
    manifest_path: Path,
    doc_id: str,
    state_file: Path,
    model: str | None,
    max_refusals: int = 3,
    cache_dir: Path | None = None,
    source_home: Path | None = None,
    python_executable: str | None = None,
) -> list[str]:
    """Prepare isolated CODEX_HOME config.toml + auth copy and return codex exec command."""
    codex_home.mkdir(parents=True, exist_ok=True)
    real_home = source_home if source_home is not None else Path.home()
    source_auth = real_home / ".codex" / "auth.json"
    if source_auth.is_file():
        shutil.copy2(source_auth, codex_home / "auth.json")

    py_exe = python_executable or sys.executable
    args_toml = ", ".join(
        _toml_quote(arg)
        for arg in _serve_cli_args(
            manifest_path,
            doc_id,
            state_file,
            max_refusals=max_refusals,
            cache_dir=cache_dir,
        )
    )
    lines: list[str] = []
    if model:
        lines.append(f"model = {_toml_quote(model)}")
    lines.extend(
        [
            "",
            "[mcp_servers.mcp_bench]",
            f"command = {_toml_quote(py_exe)}",
            f"args = [{args_toml}]",
            "required = true",
            "startup_timeout_sec = 30",
            "",
        ]
    )
    (codex_home / "config.toml").write_text("\n".join(lines), encoding="utf-8")

    cmd = [
        "codex",
        "exec",
        "--json",
        "--ephemeral",
        "--skip-git-repo-check",
        "-s",
        "read-only",
    ]
    if model:
        cmd.extend(["-m", model])
    cmd.append(prompt)
    return cmd


def parse_codex_output(
    stdout: str,
    returncode: int | None,
    _session: DocSessionSnapshot | None,
) -> ParsedCliOutput:
    """Parse Codex JSONL events, failing on non-zero exit or empty final message."""
    objs = _extract_json_objects(stdout)
    input_tokens = 0
    output_tokens = 0
    model_id: str | None = None
    models_seen: set[str] = set()
    final_messages: list[str] = []

    for obj in objs:
        if isinstance(obj.get("model"), str):
            models_seen.add(str(obj["model"]))
        usage = obj.get("usage")
        if isinstance(usage, dict):
            input_tokens = max(input_tokens, _as_int(usage.get("input_tokens")))
            output_tokens = max(output_tokens, _as_int(usage.get("output_tokens")))

        msg_type = obj.get("type")
        item = obj.get("item")
        if (
            msg_type == "item.completed"
            and isinstance(item, dict)
            and item.get("type") == "agent_message"
        ):
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                final_messages.append(text.strip())
        elif isinstance(obj.get("final_message"), str) and str(obj["final_message"]).strip():
            final_messages.append(str(obj["final_message"]).strip())

    model_id = ", ".join(sorted(models_seen)) or None
    final_text = final_messages[-1] if final_messages else ""
    if returncode != 0:
        return ParsedCliOutput(
            ok=False,
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            final_text=final_text,
            error_detail=f"codex exited with code {returncode}",
        )
    if not final_text:
        return ParsedCliOutput(
            ok=False,
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            final_text="",
            error_detail="codex exited 0 with empty final message",
        )
    return ParsedCliOutput(
        ok=True,
        model_id=model_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        final_text=final_text,
    )


def build_gemini_invocation(
    *,
    prompt: str,
    work_dir: Path,
    manifest_path: Path,
    doc_id: str,
    state_file: Path,
    model: str | None,
    max_refusals: int = 3,
    cache_dir: Path | None = None,
    python_executable: str | None = None,
) -> list[str]:
    """Write isolated .gemini/settings.json disabling built-in tools and return gemini CLI args."""
    gemini_dir = work_dir / ".gemini"
    gemini_dir.mkdir(parents=True, exist_ok=True)
    py_exe = python_executable or sys.executable
    settings_payload = {
        "tools": {
            "core": [],
            "exclude": list(_GEMINI_DISABLED_BUILTIN_TOOLS),
            "allowed": list(_GEMINI_ALLOWED_MCP_TOOLS),
        },
        "mcp": {
            "allowed": ["mcp_bench"],
        },
        "mcpServers": {
            "mcp_bench": {
                "command": py_exe,
                "args": _serve_cli_args(
                    manifest_path,
                    doc_id,
                    state_file,
                    max_refusals=max_refusals,
                    cache_dir=cache_dir,
                ),
                "trust": True,
            }
        },
    }
    (gemini_dir / "settings.json").write_text(
        json.dumps(settings_payload, indent=2),
        encoding="utf-8",
    )
    cmd = [
        "gemini",
        "-p",
        prompt,
        "-o",
        "json",
        "--approval-mode",
        "default",
        "--allowed-mcp-server-names",
        "mcp_bench",
        "--allowed-tools",
        *_GEMINI_ALLOWED_MCP_TOOLS,
    ]
    if model:
        cmd.extend(["-m", model])
    return cmd


def parse_gemini_output(stdout: str, returncode: int | None) -> ParsedCliOutput:
    """Parse Gemini CLI JSON output and map documented exit codes (1, 42, 53)."""
    objs = _extract_json_objects(stdout)
    input_tokens = 0
    output_tokens = 0
    model_id: str | None = None
    final_text = ""

    for obj in objs:
        if isinstance(obj.get("response"), str):
            final_text = str(obj["response"])
        stats = obj.get("stats")
        if isinstance(stats, dict):
            models = stats.get("models")
            if isinstance(models, dict) and models:
                model_id = ", ".join(sorted(str(key) for key in models))
                inputs = 0
                outputs = 0
                for stats_for_model in models.values():
                    if isinstance(stats_for_model, dict):
                        tokens = stats_for_model.get("tokens")
                        if isinstance(tokens, dict):
                            inputs += _as_int(tokens.get("input"))
                            outputs += _as_int(tokens.get("candidates")) or _as_int(
                                tokens.get("output")
                            )
                input_tokens = max(input_tokens, inputs)
                output_tokens = max(output_tokens, outputs)

    if returncode == 42:
        return ParsedCliOutput(
            ok=False,
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            final_text=final_text,
            error_detail="gemini rejected input (exit code 42)",
        )
    if returncode == 53:
        return ParsedCliOutput(
            ok=False,
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            final_text=final_text,
            error_detail="gemini reached turn limit (exit code 53)",
        )
    if returncode != 0:
        return ParsedCliOutput(
            ok=False,
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            final_text=final_text,
            error_detail=f"gemini exited with code {returncode}",
        )
    return ParsedCliOutput(
        ok=True,
        model_id=model_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        final_text=final_text,
    )


def _read_session_state(state_file: Path) -> DocSessionSnapshot | None:
    if not state_file.is_file():
        return None
    try:
        raw_text = read_bounded_text(state_file)
        return DocSessionSnapshot.model_validate_json(raw_text)
    except FileSizeLimitError as exc:
        raise SessionStateError(str(exc)) from exc
    except ValidationError as exc:
        raise SessionStateError(f"invalid session state: {exc}") from exc


def _resolve_doc_status(
    parsed_cli: ParsedCliOutput,
    session: DocSessionSnapshot | None,
    *,
    timed_out: bool,
) -> tuple[DocResultStatus, str | None]:
    if timed_out:
        return "timeout", "CLI subprocess timed out"
    # A verified submission is authoritative even when the CLI later exits non-zero
    # (for example after hitting max turns). The CLI error is kept only as detail.
    if session is not None and session.status == "verified":
        return "verified", (None if parsed_cli.ok else parsed_cli.error_detail)
    if session is not None and session.status == "refused":
        return "refused", "Max submission refusals reached"
    if not parsed_cli.ok:
        return "error", parsed_cli.error_detail
    return "error", "Agent exited without a verified submission"


def _write_frozen_manifest(loaded: LoadedManifest, doc: ManifestDocument, root: Path) -> Path:
    """Give the child the exact verified source and effective metadata used by the scorer."""
    suffix = loaded.doc_paths[doc.doc_id].suffix
    source_name = "source" + suffix
    (root / source_name).write_bytes(loaded.doc_bytes[doc.doc_id])
    frozen_doc = doc.model_copy(update={"file_path": source_name, "ground_truth_path": None})
    manifest_path = root / "frozen_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "golden_set_id": loaded.manifest.golden_set_id,
                "documents": [frozen_doc.model_dump(mode="json")],
            }
        ),
        encoding="utf-8",
    )
    return manifest_path


def doc_error_result(
    exc: Exception,
    settings: MCPBenchSettings,
    *,
    billing_mode: BillingMode,
    client_version: str,
) -> DriverExecutionResult:
    """Record a per-document execution failure as an error result with a scrubbed detail."""
    detail = scrub_for_log(f"{type(exc).__name__}: {exc}", settings)
    return DriverExecutionResult(
        status="error",
        client_version=client_version,
        model_id="unknown",
        billing_mode=billing_mode,
        latency_ms=0,
        error_detail=detail,
    )


def _execute_cli_doc(
    *,
    runner_name: str,
    binary_name: str,
    default_model: str,
    loaded_manifest: LoadedManifest,
    doc: ManifestDocument,
    settings: MCPBenchSettings,
    model: str | None,
    offline: bool,
    build_cmd_fn: Callable[[Path, Path, Path, str, str | None], tuple[list[str], dict[str, str]]],
    parse_fn: Callable[[str, int | None, DocSessionSnapshot | None], ParsedCliOutput],
    run_fn: Callable[..., SubprocessOutcome] | None = None,
) -> DriverExecutionResult:
    chosen_model = model or default_model
    if offline:
        return execute_offline(
            loaded_manifest,
            doc,
            settings,
            runner_name,
            "subscription",
            chosen_model,
        )

    if runner_name == "codex_cli":
        raise HarnessPreflightError(
            "Live Codex execution is disabled: MCP-only isolation is unavailable"
        )

    import mcp_bench.harness as harness_mod

    resolved_run = run_fn if run_fn is not None else harness_mod.run_isolated_subprocess

    prompt = build_extraction_prompt(doc)
    try:
        with tempfile.TemporaryDirectory(prefix=f"mcp_bench_{runner_name}_") as root_tmp:
            root_path = Path(root_tmp)
            work_dir = root_path / "work"
            work_dir.mkdir()
            state_file = root_path / "session_state.json"
            _write_frozen_manifest(loaded_manifest, doc, root_path)

            cmd, extra_env = build_cmd_fn(root_path, work_dir, state_file, prompt, model)
            outcome = resolved_run(
                cmd,
                cwd=work_dir,
                env=build_isolated_env(extra_env=extra_env),
                timeout_s=settings.cli_timeout_s,
            )
            session = _read_session_state(state_file)
            parsed = parse_fn(outcome.stdout, outcome.returncode, session)
            status, err_detail = _resolve_doc_status(parsed, session, timed_out=outcome.timed_out)
            stderr_snippet = outcome.stderr.strip()[:500]
            if outcome.returncode not in (None, 0) and stderr_snippet:
                err_detail = f"{err_detail}: {stderr_snippet}" if err_detail else stderr_snippet
            if err_detail:
                err_detail = scrub_for_log(err_detail, settings)

            return DriverExecutionResult(
                status=status,
                # The run-level client version is probed once by the runner and stored on the
                # bench run, so no per-document re-probe happens here.
                client_version="unknown",
                model_id=parsed.model_id or "unknown",
                billing_mode="subscription",
                latency_ms=outcome.duration_ms,
                input_tokens=parsed.input_tokens,
                output_tokens=parsed.output_tokens,
                cost_usd=Decimal("0.000000"),
                session=session,
                error_detail=err_detail,
            )
    except DOC_EXECUTION_ERRORS as exc:
        return doc_error_result(
            exc,
            settings,
            billing_mode="subscription",
            client_version="unknown",
        )


def execute_claude_doc(
    loaded_manifest: LoadedManifest,
    doc: ManifestDocument,
    settings: MCPBenchSettings,
    model: str | None,
    offline: bool,
    *,
    runner_name: str = "claude_cli",
    binary_name: str = "claude",
    default_model: str = "claude-sonnet",
) -> DriverExecutionResult:
    """Execute a document extraction via isolated Claude Code CLI."""
    cache_dir = settings.pages_cache_dir()

    def _build(
        root_path: Path,
        _work_dir: Path,
        state_file: Path,
        prompt: str,
        chosen_model: str | None,
    ) -> tuple[list[str], dict[str, str]]:
        cmd = build_claude_invocation(
            prompt=prompt,
            mcp_config_path=root_path / "mcp_config.json",
            manifest_path=root_path / "frozen_manifest.json",
            doc_id=doc.doc_id,
            state_file=state_file,
            model=chosen_model,
            max_turns=settings.max_turns,
            max_refusals=settings.max_refusals,
            cache_dir=cache_dir,
        )
        return cmd, {}

    return _execute_cli_doc(
        runner_name=runner_name,
        binary_name=binary_name,
        default_model=default_model,
        loaded_manifest=loaded_manifest,
        doc=doc,
        settings=settings,
        model=model,
        offline=offline,
        build_cmd_fn=_build,
        parse_fn=lambda out, rc, _snap: parse_claude_output(out, rc),
    )


def execute_codex_doc(
    loaded_manifest: LoadedManifest,
    doc: ManifestDocument,
    settings: MCPBenchSettings,
    model: str | None,
    offline: bool,
    *,
    runner_name: str = "codex_cli",
    binary_name: str = "codex",
    default_model: str = "o3",
) -> DriverExecutionResult:
    """Execute a document extraction via isolated Codex CLI."""
    if not offline:
        raise HarnessPreflightError(
            "Live Codex execution is disabled: MCP-only isolation is unavailable"
        )
    cache_dir = settings.pages_cache_dir()

    def _build(
        root_path: Path,
        _work_dir: Path,
        state_file: Path,
        prompt: str,
        chosen_model: str | None,
    ) -> tuple[list[str], dict[str, str]]:
        codex_home = root_path / "codex_home"
        cmd = build_codex_invocation(
            prompt=prompt,
            codex_home=codex_home,
            manifest_path=root_path / "frozen_manifest.json",
            doc_id=doc.doc_id,
            state_file=state_file,
            model=chosen_model,
            max_refusals=settings.max_refusals,
            cache_dir=cache_dir,
        )
        return cmd, {"CODEX_HOME": str(codex_home)}

    return _execute_cli_doc(
        runner_name=runner_name,
        binary_name=binary_name,
        default_model=default_model,
        loaded_manifest=loaded_manifest,
        doc=doc,
        settings=settings,
        model=model,
        offline=offline,
        build_cmd_fn=_build,
        parse_fn=parse_codex_output,
    )


def execute_gemini_doc(
    loaded_manifest: LoadedManifest,
    doc: ManifestDocument,
    settings: MCPBenchSettings,
    model: str | None,
    offline: bool,
    *,
    runner_name: str = "gemini_cli",
    binary_name: str = "gemini",
    default_model: str = "gemini-2.5-pro",
) -> DriverExecutionResult:
    """Execute a document extraction via isolated Gemini CLI."""
    cache_dir = settings.pages_cache_dir()

    def _build(
        root_path: Path,
        work_dir: Path,
        state_file: Path,
        prompt: str,
        chosen_model: str | None,
    ) -> tuple[list[str], dict[str, str]]:
        cmd = build_gemini_invocation(
            prompt=prompt,
            work_dir=work_dir,
            manifest_path=root_path / "frozen_manifest.json",
            doc_id=doc.doc_id,
            state_file=state_file,
            model=chosen_model,
            max_refusals=settings.max_refusals,
            cache_dir=cache_dir,
        )
        return cmd, {}

    return _execute_cli_doc(
        runner_name=runner_name,
        binary_name=binary_name,
        default_model=default_model,
        loaded_manifest=loaded_manifest,
        doc=doc,
        settings=settings,
        model=model,
        offline=offline,
        build_cmd_fn=_build,
        parse_fn=lambda out, rc, _snap: parse_gemini_output(out, rc),
    )
