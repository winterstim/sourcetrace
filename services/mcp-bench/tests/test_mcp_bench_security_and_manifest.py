import asyncio
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import psycopg
import pymupdf
import pytest
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import SecretStr

from llm_adapter import RateLimitError
from mcp_bench import harness as harness_mod
from mcp_bench.__main__ import main as cli_main
from mcp_bench.config import MCPBenchSettings
from mcp_bench.files import FileSizeLimitError, read_bounded_text
from mcp_bench.harness import (
    HarnessPreflightError,
    SubprocessOutcome,
    _execute_cli_doc,
    _scrub_for_log,
    parse_claude_output,
    probe_cli_version,
)
from mcp_bench.manifest import (
    ManifestError,
    _find_workspace_root,
    load_manifest,
    resolve_safe_manifest_path,
)
from mcp_bench.models import DocSessionSnapshot, ToolEventRecord
from mcp_bench.server import (
    BenchSession,
    handle_get_document,
    handle_get_page,
    handle_search_text,
    handle_submit_extraction,
)


def _write_pdf(path: Path, lines: list[str]) -> str:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=12)
        y += 20
    data = doc.tobytes()
    doc.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_manifest_blocks_ground_truth_traversal_and_symlink_escapes(tmp_path: Path) -> None:
    manifest_dir = tmp_path / "bench"
    manifest_dir.mkdir()
    doc_path = manifest_dir / "assets" / "doc.pdf"
    doc_id = _write_pdf(doc_path, ["Sample document line with enough characters for native parse."])

    # 1. Nested traversal in file_path ("assets/../secret.pdf")
    nested_traversal = manifest_dir / "nested_traversal.json"
    nested_traversal.write_text(
        json.dumps(
            {
                "golden_set_id": "v1.0",
                "documents": [
                    {
                        "doc_id": doc_id,
                        "doc_type": "custom_doc",
                        "mime_type": "application/pdf",
                        "file_path": "assets/../secret.pdf",
                        "page_count": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="Path traversal"):
        load_manifest(nested_traversal)

    # 2. Traversal in ground_truth_path when expected_fields is empty
    gt_traversal = manifest_dir / "gt_traversal.json"
    gt_traversal.write_text(
        json.dumps(
            {
                "golden_set_id": "v1.0",
                "documents": [
                    {
                        "doc_id": doc_id,
                        "doc_type": "custom_doc",
                        "mime_type": "application/pdf",
                        "file_path": "assets/doc.pdf",
                        "page_count": 1,
                        "ground_truth_path": "../outside.truth.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="Path traversal"):
        load_manifest(gt_traversal)

    # 3. Absolute ground_truth_path
    gt_abs = manifest_dir / "gt_abs.json"
    gt_abs.write_text(
        json.dumps(
            {
                "golden_set_id": "v1.0",
                "documents": [
                    {
                        "doc_id": doc_id,
                        "doc_type": "custom_doc",
                        "mime_type": "application/pdf",
                        "file_path": "assets/doc.pdf",
                        "page_count": 1,
                        "ground_truth_path": "/etc/passwd",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="Absolute path"):
        load_manifest(gt_abs)

    # 4. Symlink pointing outside manifest_dir (and workspace root)
    outside_dir = tmp_path / "outside_secret"
    outside_dir.mkdir()
    outside_pdf = outside_dir / "secret.pdf"
    outside_pdf.write_bytes(doc_path.read_bytes())
    symlink_path = manifest_dir / "assets" / "escape_link.pdf"
    os.symlink(outside_pdf, symlink_path)

    with pytest.raises(ManifestError, match=r"does not exist|escapes"):
        resolve_safe_manifest_path("assets/escape_link.pdf", (manifest_dir,))

    # 5. Directory dot path "." resolving to root itself must be rejected
    with pytest.raises(ManifestError):
        resolve_safe_manifest_path(".", (manifest_dir,))


def test_manifest_validation_errors_and_docs_alias_with_sidecar(tmp_path: Path) -> None:
    bench_dir = tmp_path / "custom_bench"
    bench_dir.mkdir()
    pdf_path = bench_dir / "docs" / "sample.pdf"
    doc_id = _write_pdf(pdf_path, ["Customs Declaration Weight 450.00 kg Reference CB-991"])

    sidecar_path = bench_dir / "docs" / "sample.truth.json"
    sidecar_path.write_text(
        json.dumps(
            {
                "doc_id": doc_id,
                "locale_hint": "en_GB",
                "expected_fields": {
                    "reference_code": {
                        "value": "CB-991",
                        "value_type": "string",
                        "currency": None,
                        "page_num": 1,
                        "bbox_norm": [0.1, 0.1, 0.4, 0.2],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # Uses "docs" alias key and enriches expected_fields from ground_truth_path
    alias_manifest = bench_dir / "manifest.json"
    alias_manifest.write_text(
        json.dumps(
            {
                "golden_set_id": "custom-v1",
                "docs": [
                    {
                        "doc_id": doc_id,
                        "doc_type": "custom_manifest_doc",
                        "mime_type": "application/pdf",
                        "file_path": "docs/sample.pdf",
                        "page_count": 1,
                        "locale_hint": "en_GB",
                        "ground_truth_path": "docs/sample.truth.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_manifest(alias_manifest)
    assert loaded.manifest.golden_set_id == "custom-v1"
    assert "reference_code" in loaded.docs_by_id[doc_id].expected_fields

    # Missing manifest file
    with pytest.raises(ManifestError, match="not found"):
        load_manifest(bench_dir / "missing.json")

    # Duplicate doc_id
    dup_manifest = bench_dir / "dup.json"
    entry = {
        "doc_id": doc_id,
        "doc_type": "custom_manifest_doc",
        "mime_type": "application/pdf",
        "file_path": "docs/sample.pdf",
        "page_count": 1,
    }
    dup_manifest.write_text(
        json.dumps({"golden_set_id": "dup", "documents": [entry, entry]}),
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="Duplicate doc_id"):
        load_manifest(dup_manifest)

    # Sidecar doc_id mismatch
    wrong_sidecar = bench_dir / "docs" / "wrong.truth.json"
    wrong_sidecar.write_text(
        json.dumps({"doc_id": "b" * 64, "expected_fields": {}}),
        encoding="utf-8",
    )
    mismatch_manifest = bench_dir / "mismatch.json"
    mismatch_manifest.write_text(
        json.dumps(
            {
                "golden_set_id": "mismatch",
                "documents": [
                    {
                        "doc_id": doc_id,
                        "doc_type": "custom_manifest_doc",
                        "mime_type": "application/pdf",
                        "file_path": "docs/sample.pdf",
                        "page_count": 1,
                        "ground_truth_path": "docs/wrong.truth.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="doc_id"):
        load_manifest(mismatch_manifest)


def test_mcp_server_never_leaks_host_paths_in_responses_or_errors(
    golden_manifest_path: Path,
    tmp_path: Path,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    host_doc_path = loaded.doc_paths[doc.doc_id]
    png_dir = tmp_path / "sensitive_png_dir"
    cache_dir = tmp_path / "sensitive_cache_dir"
    state_file = tmp_path / "sensitive_state_dir" / "state.json"

    session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=frozenset({doc.doc_id}),
        render_png_dir=png_dir,
        cache_dir=cache_dir,
        state_file=state_file,
    )

    async def _exercise() -> None:
        meta = await handle_get_document(session, doc.doc_id)
        page = await handle_get_page(session, doc.doc_id, 1)
        search = await handle_search_text(session, doc.doc_id, page.tokens[0].text)
        sub = await handle_submit_extraction(session, doc.doc_id, [])

        all_payloads = (
            meta.model_dump_json()
            + page.model_dump_json()
            + search.model_dump_json()
            + sub.model_dump_json()
            + session.get_snapshot(doc.doc_id).model_dump_json()
        )
        for forbidden in (
            str(tmp_path),
            str(host_doc_path),
            str(host_doc_path.parent),
            str(loaded.manifest_path),
            str(png_dir),
            str(cache_dir),
        ):
            assert forbidden not in all_payloads

    asyncio.run(_exercise())

    # Also verify corrupt PDF ToolError does not expose host directory paths
    secret_host_dir = tmp_path / "private_host_root"
    secret_host_dir.mkdir()
    corrupt_pdf = secret_host_dir / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"NOT_A_PDF_HEADER")
    corrupt_id = hashlib.sha256(b"NOT_A_PDF_HEADER").hexdigest()
    corrupt_manifest = secret_host_dir / "manifest.json"
    corrupt_manifest.write_text(
        json.dumps(
            {
                "golden_set_id": "corrupt-v1",
                "documents": [
                    {
                        "doc_id": corrupt_id,
                        "doc_type": "corrupt_doc",
                        "mime_type": "application/pdf",
                        "file_path": "corrupt.pdf",
                        "page_count": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    corrupt_loaded = load_manifest(corrupt_manifest)
    corrupt_session = BenchSession(
        loaded_manifest=corrupt_loaded,
        cache_dir=tmp_path / "corrupt_cache",
    )

    with pytest.raises(ToolError) as exc_info:
        asyncio.run(handle_get_document(corrupt_session, corrupt_id))

    err_msg = str(exc_info.value)
    assert str(secret_host_dir) not in err_msg
    assert str(corrupt_pdf) not in err_msg


def test_secret_redaction_in_harness_errors_tool_events_and_cli(
    golden_manifest_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_db = "postgres://bench_user:super_secret_pw_123@db.example.com:5432/prod"
    secret_openai = "sk-proj-secretOpenAIKey987654"
    secret_anthropic = "sk-ant-secretAnthropicKey12345"
    secret_gemini = "AIzaSySecretGeminiKeyABCDEF"
    monkeypatch.setenv("LLM_API_KEY", secret_openai)
    monkeypatch.setenv("ACME_API_KEY", secret_anthropic)
    monkeypatch.setenv("ANOTHER_VENDOR_API_KEY", secret_gemini)

    settings = MCPBenchSettings(
        env="ci",
        database_url=SecretStr(secret_db),
    )

    scrubbed = _scrub_for_log(
        f"fail db={secret_db} openai={secret_openai} ant={secret_anthropic} gem={secret_gemini}",
        settings,
    )
    assert "super_secret_pw_123" not in scrubbed
    assert secret_openai not in scrubbed
    assert secret_anthropic not in scrubbed
    assert secret_gemini not in scrubbed
    assert "***REDACTED***" in scrubbed

    # probe_cli_version redacts secrets emitted by a failing CLI binary
    def _failing_probe(_cmd: list[str], **_kwargs: object) -> SubprocessOutcome:
        return SubprocessOutcome(
            returncode=1,
            stdout="",
            stderr=f"auth failed with {secret_openai} and {secret_db}",
            timed_out=False,
            duration_ms=5,
        )

    with pytest.raises(HarnessPreflightError) as pre_exc:
        probe_cli_version(
            "claude",
            settings,
            which_fn=lambda _b: "/usr/bin/claude",
            run_fn=_failing_probe,
        )
    assert secret_openai not in str(pre_exc.value)
    assert "super_secret_pw_123" not in str(pre_exc.value)

    # _execute_cli_doc redacts secrets from subprocess stderr/error_detail
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    monkeypatch.setattr(harness_mod, "probe_cli_version", lambda _bin, _s: "claude 2.1")

    def _failing_cli(_cmd: list[str], **_kwargs: object) -> SubprocessOutcome:
        return SubprocessOutcome(
            returncode=1,
            stdout="",
            stderr=f"fatal error token={secret_anthropic} db={secret_db}",
            timed_out=False,
            duration_ms=12,
        )

    monkeypatch.setattr(harness_mod, "run_isolated_subprocess", _failing_cli)
    res = _execute_cli_doc(
        runner_name="claude_cli",
        binary_name="claude",
        default_model="claude-sonnet",
        loaded_manifest=loaded,
        doc=doc,
        settings=settings,
        model=None,
        offline=False,
        build_cmd_fn=lambda _r, _w, _s, _p, _m: (["claude", "-p", "x"], {}),
        parse_fn=lambda out, rc, _snap: parse_claude_output(out, rc),
    )
    assert res.status == "error"
    assert res.error_detail is not None
    assert "fatal error" in res.error_detail
    assert secret_anthropic not in res.error_detail
    assert "super_secret_pw_123" not in res.error_detail

    # LLM AdapterError also redacts secrets in error_detail
    def _boom_adapter(*_args: object, **_kwargs: object) -> object:
        raise RateLimitError(f"429 for key {secret_openai}")

    monkeypatch.setattr(harness_mod, "call_structured", _boom_adapter)
    compat_driver = harness_mod.get_driver("llm")
    compat_res = compat_driver.execute_doc(loaded, doc, settings, "compat-model", False, uuid4())
    assert compat_res.status == "error"
    assert compat_res.error_detail is not None
    assert secret_openai not in compat_res.error_detail
    assert "***REDACTED***" in compat_res.error_detail

    # ToolEventRecord schema must never include host paths or freeform error details
    assert set(ToolEventRecord.model_fields) == {
        "seq",
        "tool_name",
        "accepted",
        "reason_code",
        "duration_ms",
    }
    assert set(DocSessionSnapshot.model_fields) >= {"tool_events"}
    # CLI stderr redacts settings secrets on error exit
    monkeypatch.setenv("DATABASE_URL", secret_db)
    bad_manifest = tmp_path / "does_not_exist.json"
    monkeypatch.setattr(
        "mcp_bench.__main__.load_manifest",
        lambda _p: (_ for _ in ()).throw(ManifestError(f"Cannot connect {secret_db}")),
    )
    rc = cli_main(["score", "--manifest", str(bad_manifest), "--submissions", str(bad_manifest)])
    assert rc == 1
    err_out = capsys.readouterr().err
    assert "super_secret_pw_123" not in err_out
    assert "***REDACTED***" in err_out


def test_persist_state_oserror_does_not_leak_host_paths(
    golden_manifest_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    secret_state_path = tmp_path / "private_state_dir" / "state.json"
    session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=frozenset({doc.doc_id}),
        cache_dir=tmp_path / "cache",
        state_file=secret_state_path,
    )

    def _boom_write(_target: Path, _text: str) -> None:
        raise OSError(13, "Permission denied", str(secret_state_path))

    monkeypatch.setattr("mcp_bench.server.atomic_write_text", _boom_write)
    with pytest.raises(ToolError) as exc_info:
        session.persist_state(doc.doc_id)
    assert str(tmp_path) not in str(exc_info.value)
    assert str(secret_state_path) not in str(exc_info.value)


def test_adapter_secret_redaction_cli_error_handling_and_size_caps(
    golden_manifest_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_compat = "compat-super-secret-token-xyz"
    secret_model = "model-super-secret-token-abc"
    monkeypatch.setenv("LLM_API_KEY", secret_compat)
    monkeypatch.setenv("ACME_API_KEY", secret_model)

    settings = MCPBenchSettings(env="ci", data_dir=tmp_path / "data")
    scrubbed = _scrub_for_log(f"err compat={secret_compat} model={secret_model}", settings)
    assert secret_compat not in scrubbed
    assert secret_model not in scrubbed

    # __main__ catches AdapterError and psycopg.Error cleanly with redacted stderr
    monkeypatch.setattr(
        "mcp_bench.__main__.run_benchmark",
        lambda *_a, **_kw: (_ for _ in ()).throw(RateLimitError(f"rate limit {secret_compat}")),
    )
    rc_adapter = cli_main(["run", "--manifest", str(golden_manifest_path), "--offline", "--no-db"])
    assert rc_adapter == 1
    err_adapter = capsys.readouterr().err
    assert secret_compat not in err_adapter
    assert "RateLimitError" in err_adapter

    monkeypatch.setattr(
        "mcp_bench.__main__.load_benchmark_summary",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            psycopg.OperationalError(f"conn failed postgres://u:{secret_model}@db:5432/app")
        ),
    )
    rc_db = cli_main(["report", "--output-dir", str(tmp_path / "out")])
    assert rc_db == 1
    err_db = capsys.readouterr().err
    assert secret_model not in err_db
    assert "OperationalError" in err_db

    # Size cap rejects oversized files cleanly
    big_file = tmp_path / "big.json"
    big_file.write_text("x" * 200, encoding="utf-8")
    with pytest.raises(FileSizeLimitError):
        read_bounded_text(big_file, max_bytes=100)

    monkeypatch.setattr(
        "mcp_bench.manifest.read_bounded_text", lambda p: read_bounded_text(p, max_bytes=50)
    )
    with pytest.raises(ManifestError, match="exceeds limit"):
        load_manifest(golden_manifest_path)

    # resolve_safe_manifest_path rejects directory entries (must be .is_file())
    subdir = tmp_path / "assets_dir"
    subdir.mkdir()
    with pytest.raises(ManifestError):
        resolve_safe_manifest_path("assets_dir", (tmp_path,))

    # _find_workspace_root ignores external pyproject.toml without .git
    ext_root = tmp_path / "external_proj"
    nested = ext_root / "sub"
    nested.mkdir(parents=True)
    (ext_root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    assert _find_workspace_root(nested) == nested
