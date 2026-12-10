import asyncio
import json
import sys
from pathlib import Path

import anyio
import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.memory import create_client_server_memory_streams

from core_verify import (
    FieldCandidate,
    ReasonCode,
    TokenCitation,
    parse_document,
    verify_extraction,
)
from mcp_bench.harness import _find_tokens_for_expected, build_isolated_env
from mcp_bench.manifest import ManifestError, load_manifest
from mcp_bench.models import DocSessionSnapshot, PageTokenOut
from mcp_bench.server import (
    BenchSession,
    create_mcp_server,
    handle_get_document,
    handle_get_page,
    handle_search_text,
    handle_submit_extraction,
)


def test_manifest_blocks_path_traversal_and_absolute_paths(tmp_path: Path) -> None:
    doc_id = "a" * 64
    bad_rel = tmp_path / "bad_rel.json"
    bad_rel.write_text(
        json.dumps(
            {
                "golden_set_id": "v1.0",
                "documents": [
                    {
                        "doc_id": doc_id,
                        "doc_type": "custom_doc",
                        "mime_type": "application/pdf",
                        "file_path": "../secret.pdf",
                        "page_count": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="Path traversal"):
        load_manifest(bad_rel)

    bad_abs = tmp_path / "bad_abs.json"
    bad_abs.write_text(
        json.dumps(
            {
                "golden_set_id": "v1.0",
                "documents": [
                    {
                        "doc_id": doc_id,
                        "doc_type": "custom_doc",
                        "mime_type": "application/pdf",
                        "file_path": "/etc/passwd",
                        "page_count": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="Absolute path"):
        load_manifest(bad_abs)


def test_mcp_server_tools_schema_and_no_host_paths(
    golden_manifest_path: Path,
    tmp_path: Path,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    png_dir = tmp_path / "pngs"
    cache_dir = tmp_path / "cache"
    state_file = tmp_path / "state" / "session.json"

    session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=frozenset({doc.doc_id}),
        render_png_dir=png_dir,
        cache_dir=cache_dir,
        state_file=state_file,
    )
    server = create_mcp_server(session)

    async def _exercise() -> None:
        tools = await server.list_tools()
        names = {t.name for t in tools}
        assert names == {"get_document", "get_page", "search_text", "submit_extraction"}

        doc_res = await server.call_tool("get_document", {"doc_id": doc.doc_id})
        assert doc_res.structured_content is not None
        assert doc_res.structured_content["doc_id"] == doc.doc_id
        assert doc_res.structured_content["page_count"] == doc.page_count
        assert str(tmp_path) not in json.dumps(doc_res.structured_content)

        page_res = await server.call_tool("get_page", {"doc_id": doc.doc_id, "page_num": 1})
        assert page_res.structured_content is not None
        page_data = page_res.structured_content
        assert "[p1_t" in page_data["text"]
        assert page_data["width_pt"] > 0
        assert page_data["height_pt"] > 0
        assert page_data["image_filename"] == f"{doc.doc_id}_p1.png"
        assert "/" not in page_data["image_filename"]
        assert str(tmp_path) not in json.dumps(page_data)
        assert (png_dir / f"{doc.doc_id}_p1.png").is_file()

        first_field_val = str(next(iter(doc.expected_fields.values())).value)
        search_res = await server.call_tool(
            "search_text",
            {"doc_id": doc.doc_id, "query": first_field_val.split()[0]},
        )
        assert search_res.structured_content is not None
        assert len(search_res.structured_content["matches"]) >= 1
        first_hit = search_res.structured_content["matches"][0]
        assert first_hit["token_id"].startswith("p1_t")
        assert len(first_hit["bbox_norm"]) == 4

        other_doc = loaded.manifest.documents[1]
        with pytest.raises(ToolError):
            await server.call_tool("get_document", {"doc_id": other_doc.doc_id})

        with pytest.raises(ToolError):
            await server.call_tool("get_document", {"doc_id": "../etc/passwd"})

    asyncio.run(_exercise())
    assert state_file.is_file()
    snapshot = DocSessionSnapshot.model_validate_json(state_file.read_text(encoding="utf-8"))
    assert [e.tool_name for e in snapshot.tool_events] == [
        "get_document",
        "get_page",
        "search_text",
    ]


def test_mcp_protocol_memory_streams_roundtrip(
    golden_manifest_path: Path,
    tmp_path: Path,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=frozenset({doc.doc_id}),
        cache_dir=tmp_path / "cache",
    )
    server = create_mcp_server(session)

    async def _exercise_protocol() -> None:
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            c_read, c_write = client_streams
            s_read, s_write = server_streams

            async def _run_server() -> None:
                await server._lowlevel_server.run(
                    s_read,
                    s_write,
                    server._lowlevel_server.create_initialization_options(),
                )

            async with anyio.create_task_group() as tg:
                tg.start_soon(_run_server)
                async with ClientSession(c_read, c_write) as client:
                    await client.initialize()
                    listed = await client.list_tools()
                    assert {t.name for t in listed.tools} == {
                        "get_document",
                        "get_page",
                        "search_text",
                        "submit_extraction",
                    }
                    result = await client.call_tool("get_document", {"doc_id": doc.doc_id})
                    assert not result.is_error
                    assert result.structured_content is not None
                    assert result.structured_content["doc_id"] == doc.doc_id

                    bad = await client.call_tool(
                        "search_text", {"doc_id": doc.doc_id, "query": "  "}
                    )
                    assert bad.is_error
                tg.cancel_scope.cancel()

    asyncio.run(_exercise_protocol())


def test_submit_extraction_refusal_loop_max_three_and_self_correction(
    golden_manifest_path: Path,
    tmp_path: Path,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    field_name, expected = next(iter(doc.expected_fields.items()))

    session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=frozenset({doc.doc_id}),
        cache_dir=tmp_path / "cache",
        max_refusals=3,
    )

    async def _exercise_loop() -> None:
        page = await handle_get_page(session, doc.doc_id, expected.page_num)
        matched_tokens = _find_tokens_for_expected(
            [
                PageTokenOut(token_id=t.token_id, text=t.text, bbox_norm=t.bbox_norm)
                for t in page.tokens
            ],
            expected,
        )
        assert matched_tokens

        bad_token_cand = FieldCandidate(
            field_path=field_name,
            value=expected.value,
            value_type=expected.value_type,
            currency=expected.currency,
            citation=TokenCitation(
                page_num=expected.page_num,
                token_ids=["p1_t9999"],
                source_quote=str(expected.value),
            ),
        )
        for attempt_idx, expected_remaining in ((1, 2), (2, 1), (3, 0)):
            res = await handle_submit_extraction(session, doc.doc_id, [bad_token_cand])
            assert res.status == "refused"
            assert res.refusal_count == attempt_idx
            assert res.remaining_attempts == expected_remaining
            assert res.failures[0].reason_code == ReasonCode.TOKEN_MISMATCH.value

        good_cand = FieldCandidate(
            field_path=field_name,
            value=expected.value,
            value_type=expected.value_type,
            currency=expected.currency,
            citation=TokenCitation(
                page_num=expected.page_num,
                token_ids=[t.token_id for t in matched_tokens],
                source_quote=" ".join(t.text for t in matched_tokens),
            ),
        )
        accepted = await handle_submit_extraction(session, doc.doc_id, [good_cand])
        assert accepted.status == "accepted"
        assert accepted.verified_fields == [field_name]
        assert accepted.failures == []

    asyncio.run(_exercise_loop())


def test_submit_extraction_hits_refused_limit_reached_on_fourth_refusal(
    golden_manifest_path: Path,
    tmp_path: Path,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    field_name, expected = next(iter(doc.expected_fields.items()))

    session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=frozenset({doc.doc_id}),
        cache_dir=tmp_path / "cache",
        max_refusals=3,
    )

    bad_cand = FieldCandidate(
        field_path=field_name,
        value=expected.value,
        value_type=expected.value_type,
        currency=expected.currency,
        citation=None,
    )

    async def _exercise_limit() -> None:
        for _ in range(3):
            res = await handle_submit_extraction(session, doc.doc_id, [bad_cand])
            assert res.status == "refused"
            assert res.failures[0].reason_code == ReasonCode.NO_CITATION.value

        fourth = await handle_submit_extraction(session, doc.doc_id, [bad_cand])
        assert fourth.status == "refused_limit_reached"
        assert fourth.refusal_count == 4
        assert fourth.remaining_attempts == 0

        fifth = await handle_submit_extraction(session, doc.doc_id, [bad_cand])
        assert fifth.status == "refused_limit_reached"
        assert session.get_snapshot(doc.doc_id).status == "refused"

    asyncio.run(_exercise_limit())


def test_verifier_parity_matches_core_verify_reason_codes(
    golden_manifest_path: Path,
    tmp_path: Path,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    parsed = parse_document(
        loaded.doc_paths[doc.doc_id],
        doc.doc_id,
        cache_dir=tmp_path / "cache",
    )
    first_tok = parsed.pages[0].tokens[0]
    candidates = [
        FieldCandidate(
            field_path="missing_cit",
            value="anything",
            value_type="string",
            citation=None,
        ),
        FieldCandidate(
            field_path="bad_tok",
            value="anything",
            value_type="string",
            citation=TokenCitation(page_num=1, token_ids=["p1_t9999"], source_quote="anything"),
        ),
        FieldCandidate(
            field_path="wrong_val",
            value="DIFFERENT_VALUE_XYZ",
            value_type="string",
            citation=TokenCitation(
                page_num=1,
                token_ids=[first_tok.token_id],
                source_quote=first_tok.text,
            ),
        ),
    ]
    direct_report = verify_extraction(parsed, candidates, locale_hint=doc.locale_hint)
    direct_codes = {r.field_path: r.reason_code.value for r in direct_report.rejected}

    session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=frozenset({doc.doc_id}),
        cache_dir=tmp_path / "cache2",
    )

    async def _submit() -> None:
        await handle_get_document(session, doc.doc_id)
        await handle_search_text(session, doc.doc_id, first_tok.text)
        res = await handle_submit_extraction(session, doc.doc_id, candidates)
        assert res.status == "refused"
        mcp_codes = {f.field_path: f.reason_code for f in res.failures}
        assert mcp_codes == direct_codes

    asyncio.run(_submit())


def test_stdio_serve_subprocess_roundtrip(
    golden_manifest_path: Path,
    tmp_path: Path,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    state_file = tmp_path / "stdio_state.json"
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "mcp_bench",
            "serve",
            "--manifest",
            str(golden_manifest_path),
            "--doc-id",
            doc.doc_id,
            "--state-file",
            str(state_file),
        ],
        env=build_isolated_env({"DATA_DIR": str(tmp_path / "data")}),
    )

    async def _run() -> None:
        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as client,
        ):
            await client.initialize()
            tools = await client.list_tools()
            assert {t.name for t in tools.tools} == {
                "get_document",
                "get_page",
                "search_text",
                "submit_extraction",
            }
            res = await client.call_tool("get_document", {"doc_id": doc.doc_id})
            assert not res.is_error
            assert res.structured_content is not None
            assert res.structured_content["doc_id"] == doc.doc_id

    asyncio.run(_run())
    assert state_file.is_file()
