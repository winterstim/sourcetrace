import asyncio
import hashlib
import json
from pathlib import Path

import pymupdf
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from core_verify import FieldCandidate, ReasonCode, TokenCitation
from mcp_bench.manifest import load_manifest
from mcp_bench.server import (
    BenchSession,
    create_mcp_server,
    handle_get_document,
    handle_get_page,
    handle_search_text,
    handle_submit_extraction,
)


def _create_pdf_and_manifest(
    base_dir: Path,
    *,
    lines: list[str],
    rotation_deg: int = 0,
    locale_hint: str = "en_US",
) -> tuple[Path, str]:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    y = 60
    for line in lines:
        page.insert_text((50, y), line, fontsize=11)
        y += 22
    if rotation_deg:
        page.set_rotation(rotation_deg)
    pdf_bytes = doc.tobytes()
    doc.close()

    doc_id = hashlib.sha256(pdf_bytes).hexdigest()
    pdf_path = base_dir / f"{doc_id}.pdf"
    pdf_path.write_bytes(pdf_bytes)

    manifest_path = base_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "golden_set_id": "edge-v1",
                "documents": [
                    {
                        "doc_id": doc_id,
                        "doc_type": "custom_doc",
                        "mime_type": "application/pdf",
                        "file_path": f"{doc_id}.pdf",
                        "page_count": 1,
                        "locale_hint": locale_hint,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return manifest_path, doc_id


def test_search_text_literal_case_whitespace_and_bounds(tmp_path: Path) -> None:
    lines = [
        "Header Amount $1,000.00 (USD) Alpha Beta",
        *[f"Repeated Target Line Number {idx:02d}" for idx in range(30)],
    ]
    manifest_path, doc_id = _create_pdf_and_manifest(tmp_path, lines=lines)
    loaded = load_manifest(manifest_path)
    session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=frozenset({doc_id}),
        cache_dir=tmp_path / "cache",
    )

    async def _exercise() -> None:
        # Regex metacharacters must be searched literally, never as regex
        regex_wild = await handle_search_text(session, doc_id, ".*")
        assert regex_wild.matches == []

        regex_bracket = await handle_search_text(session, doc_id, "[0-9]+")
        assert regex_bracket.matches == []

        literal_currency = await handle_search_text(session, doc_id, "$1,000.00 (USD)")
        assert len(literal_currency.matches) == 1
        assert "$1,000.00" in literal_currency.matches[0].snippet

        # Case-insensitive and whitespace-normalized multi-word match
        case_ws = await handle_search_text(session, doc_id, "  alpha   BETA  ")
        assert len(case_ws.matches) == 1
        assert len(case_ws.matches[0].token_ids) >= 2

        # Capped at _MAX_SEARCH_MATCHES = 25 even when 30 lines match
        bounded = await handle_search_text(session, doc_id, "repeated target")
        assert len(bounded.matches) == 25

        # Empty/whitespace query raises ToolError and logs EMPTY_QUERY event
        with pytest.raises(ToolError, match="empty"):
            await handle_search_text(session, doc_id, "   \t\n  ")

    asyncio.run(_exercise())

    events = session.get_snapshot(doc_id).tool_events
    assert events[-1].tool_name == "search_text"
    assert events[-1].accepted is False
    assert events[-1].reason_code == "EMPTY_QUERY"


def test_get_page_out_of_range_and_unknown_doc_ids(
    golden_manifest_path: Path,
    tmp_path: Path,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    other_doc = loaded.manifest.documents[1]
    session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=frozenset({doc.doc_id}),
        cache_dir=tmp_path / "cache",
    )
    server = create_mcp_server(session)

    async def _exercise() -> None:
        for bad_page in (0, -1, doc.page_count + 1):
            with pytest.raises(ToolError, match="out of range"):
                await handle_get_page(session, doc.doc_id, bad_page)

        with pytest.raises(ToolError, match="out of range"):
            await server.call_tool("get_page", {"doc_id": doc.doc_id, "page_num": 0})

        unknown_hex = "9" * 64
        unrestricted_session = BenchSession(
            loaded_manifest=loaded,
            allowed_doc_ids=None,
            cache_dir=tmp_path / "cache_unrestricted",
        )
        with pytest.raises(ToolError, match="Unknown doc_id"):
            await handle_get_document(unrestricted_session, unknown_hex)

        with pytest.raises(ToolError, match="not accessible"):
            await handle_get_page(session, other_doc.doc_id, 1)

        with pytest.raises(ToolError, match="64-character"):
            await handle_submit_extraction(session, "not-a-hex-doc-id", [])

    asyncio.run(_exercise())

    page_events = [
        ev for ev in session.get_snapshot(doc.doc_id).tool_events if ev.tool_name == "get_page"
    ]
    assert len(page_events) == 4
    assert all(ev.accepted is False and ev.reason_code == "PAGE_OUT_OF_RANGE" for ev in page_events)


def test_submit_extraction_feedback_distinctions_partial_and_post_limit(tmp_path: Path) -> None:
    manifest_path, doc_id = _create_pdf_and_manifest(
        tmp_path,
        lines=[
            "Total Amount $1245.50 EUR Reference Code ACME-77",
            "Ambiguous Date 03/04/2026 Clear Date 2026-05-19",
        ],
        locale_hint="en_US",
    )
    loaded = load_manifest(manifest_path)
    session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=frozenset({doc_id}),
        cache_dir=tmp_path / "cache",
        max_refusals=3,
    )

    async def _exercise() -> None:
        page = await handle_get_page(session, doc_id, 1)
        by_text = {t.text: t for t in page.tokens}

        # 1. Empty fields submission -> SCHEMA_INVALID refusal (#1)
        empty_res = await handle_submit_extraction(session, doc_id, [])
        assert empty_res.status == "refused"
        assert empty_res.refusal_count == 1
        assert empty_res.remaining_attempts == 2
        assert empty_res.failures[0].reason_code == ReasonCode.SCHEMA_INVALID.value

        # 2. Mixed submission: valid string + TOKEN_MISMATCH + numeric/date VALUE_MISMATCH (#2)
        amt_tok = by_text["$1245.50"]
        ref_tok = by_text["ACME-77"]
        clear_date_tok = by_text["2026-05-19"]
        mixed_res = await handle_submit_extraction(
            session,
            doc_id,
            [
                FieldCandidate(
                    field_path="ref_code",
                    value="ACME-77",
                    value_type="string",
                    citation=TokenCitation(
                        page_num=1,
                        token_ids=[ref_tok.token_id],
                        source_quote="ACME-77",
                    ),
                ),
                FieldCandidate(
                    field_path="bad_tok_field",
                    value="ACME-77",
                    value_type="string",
                    citation=TokenCitation(
                        page_num=1,
                        token_ids=["p1_t9999"],
                        source_quote="ACME-77",
                    ),
                ),
                FieldCandidate(
                    field_path="wrong_amount",
                    value=9999.00,
                    value_type="currency",
                    currency="USD",
                    citation=TokenCitation(
                        page_num=1,
                        token_ids=[amt_tok.token_id],
                        source_quote="$1245.50",
                    ),
                ),
                FieldCandidate(
                    field_path="wrong_date",
                    value="2026-12-25",
                    value_type="date",
                    citation=TokenCitation(
                        page_num=1,
                        token_ids=[clear_date_tok.token_id],
                        source_quote="2026-05-19",
                    ),
                ),
            ],
        )
        assert mixed_res.status == "refused"
        assert mixed_res.refusal_count == 2
        assert mixed_res.remaining_attempts == 1
        assert mixed_res.verified_fields == ["ref_code"]
        codes = {f.field_path: f.reason_code for f in mixed_res.failures}
        assert codes["bad_tok_field"] == ReasonCode.TOKEN_MISMATCH.value
        assert codes["wrong_amount"] == ReasonCode.VALUE_MISMATCH.value
        assert codes["wrong_date"] == ReasonCode.VALUE_MISMATCH.value

        # 3. Source-quote mismatch on valid token -> TOKEN_MISMATCH (#3)
        quote_mismatch = await handle_submit_extraction(
            session,
            doc_id,
            [
                FieldCandidate(
                    field_path="quote_bad",
                    value="ACME-77",
                    value_type="string",
                    citation=TokenCitation(
                        page_num=1,
                        token_ids=[ref_tok.token_id],
                        source_quote="COMPLETELY DIFFERENT QUOTE",
                    ),
                )
            ],
        )
        assert quote_mismatch.status == "refused"
        assert quote_mismatch.refusal_count == 3
        assert quote_mismatch.remaining_attempts == 0
        assert quote_mismatch.failures[0].reason_code == ReasonCode.TOKEN_MISMATCH.value

        # 4. 4th refusal hits refused_limit_reached
        fourth = await handle_submit_extraction(session, doc_id, [])
        assert fourth.status == "refused_limit_reached"
        assert fourth.refusal_count == 4
        assert fourth.remaining_attempts == 0
        assert session.get_snapshot(doc_id).status == "refused"
        attempts_at_limit = session.get_snapshot(doc_id).attempts

        # 5. Post-limit 5th submission with VALID candidate still short-circuits
        fifth = await handle_submit_extraction(
            session,
            doc_id,
            [
                FieldCandidate(
                    field_path="ref_code",
                    value="ACME-77",
                    value_type="string",
                    citation=TokenCitation(
                        page_num=1,
                        token_ids=[ref_tok.token_id],
                        source_quote="ACME-77",
                    ),
                )
            ],
        )
        assert fifth.status == "refused_limit_reached"
        assert fifth.verified_fields == []
        assert fifth.remaining_attempts == 0
        assert session.get_snapshot(doc_id).attempts == attempts_at_limit
        assert session.get_snapshot(doc_id).refusal_count == 4

    asyncio.run(_exercise())

    snap = session.get_snapshot(doc_id)
    assert snap.total_submitted_candidates == 5
    assert snap.total_verified_candidates == 1
    submit_events = [ev for ev in snap.tool_events if ev.tool_name == "submit_extraction"]
    assert submit_events[-1].reason_code == "REFUSAL_LIMIT_REACHED"
    assert submit_events[-2].reason_code == "REFUSAL_LIMIT_REACHED"


def test_server_handles_rotated_pdf_and_corrupt_pdf(tmp_path: Path) -> None:
    rot_dir = tmp_path / "rotated"
    rot_dir.mkdir()
    manifest_path, doc_id = _create_pdf_and_manifest(
        rot_dir,
        lines=["Rotated Document Reference ROT-42 Amount 512.00 USD"],
        rotation_deg=90,
    )
    loaded = load_manifest(manifest_path)
    session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=frozenset({doc_id}),
        cache_dir=tmp_path / "rot_cache",
    )

    async def _exercise_rotated() -> None:
        page = await handle_get_page(session, doc_id, 1)
        assert page.rotation_applied == 90
        assert page.tokens
        for tok in page.tokens:
            x0, y0, x1, y1 = tok.bbox_norm
            assert 0.0 <= x0 < x1 <= 1.0
            assert 0.0 <= y0 < y1 <= 1.0

        rot_tok = next(t for t in page.tokens if t.text == "ROT-42")
        res = await handle_submit_extraction(
            session,
            doc_id,
            [
                FieldCandidate(
                    field_path="ref",
                    value="ROT-42",
                    value_type="string",
                    citation=TokenCitation(
                        page_num=1,
                        token_ids=[rot_tok.token_id],
                        source_quote="ROT-42",
                    ),
                )
            ],
        )
        assert res.status == "accepted"

    asyncio.run(_exercise_rotated())

    # Empty 0-byte PDF raises ToolError and logs PARSE_ERROR
    bad_dir = tmp_path / "empty_pdf"
    bad_dir.mkdir()
    empty_pdf = bad_dir / "empty.pdf"
    empty_pdf.write_bytes(b"")
    empty_id = hashlib.sha256(b"").hexdigest()
    empty_manifest = bad_dir / "manifest.json"
    empty_manifest.write_text(
        json.dumps(
            {
                "golden_set_id": "empty-v1",
                "documents": [
                    {
                        "doc_id": empty_id,
                        "doc_type": "custom_doc",
                        "mime_type": "application/pdf",
                        "file_path": "empty.pdf",
                        "page_count": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    bad_loaded = load_manifest(empty_manifest)
    bad_session = BenchSession(loaded_manifest=bad_loaded, cache_dir=tmp_path / "bad_cache")
    with pytest.raises(ToolError):
        asyncio.run(handle_get_document(bad_session, empty_id))
    events = bad_session.get_snapshot(empty_id).tool_events
    assert len(events) == 1
    assert events[0].accepted is False
    assert events[0].reason_code == "PARSE_ERROR"


def test_server_verified_lock_partial_resubmission_and_tool_call_cap(tmp_path: Path) -> None:
    manifest_path, doc_id = _create_pdf_and_manifest(
        tmp_path,
        lines=["Reference ACME-77 Total $1245.50 USD"],
        locale_hint="en_US",
    )
    loaded = load_manifest(manifest_path)
    session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=frozenset({doc_id}),
        cache_dir=tmp_path / "cache",
        max_refusals=3,
        max_tool_calls=6,
    )

    async def _exercise() -> None:
        page = await handle_get_page(session, doc_id, 1)
        by_text = {t.text: t for t in page.tokens}
        ref_tok = by_text["ACME-77"]
        amt_tok = by_text["$1245.50"]

        # 1. Partial submission: ref_code succeeds, amount fails
        partial = await handle_submit_extraction(
            session,
            doc_id,
            [
                FieldCandidate(
                    field_path="ref_code",
                    value="ACME-77",
                    value_type="string",
                    citation=TokenCitation(
                        page_num=1, token_ids=[ref_tok.token_id], source_quote="ACME-77"
                    ),
                ),
                FieldCandidate(
                    field_path="amount",
                    value=999.00,
                    value_type="currency",
                    currency="USD",
                    citation=TokenCitation(
                        page_num=1, token_ids=[amt_tok.token_id], source_quote="$1245.50"
                    ),
                ),
            ],
        )
        assert partial.status == "refused"
        assert partial.verified_fields == ["ref_code"]

        # 2. Resubmit ONLY previously rejected field -> preserves earlier verified ref_code
        accepted = await handle_submit_extraction(
            session,
            doc_id,
            [
                FieldCandidate(
                    field_path="amount",
                    value=1245.50,
                    value_type="currency",
                    currency="USD",
                    citation=TokenCitation(
                        page_num=1, token_ids=[amt_tok.token_id], source_quote="$1245.50"
                    ),
                )
            ],
        )
        assert accepted.status == "accepted"
        assert accepted.verified_fields == ["ref_code", "amount"]
        snap = session.get_snapshot(doc_id)
        assert snap.status == "verified"
        assert [vf.field_path for vf in snap.verified_fields] == ["ref_code", "amount"]
        attempts_before_lock = snap.attempts
        refusals_before_lock = snap.refusal_count

        # 3. Terminal verified state is locked: later submissions cannot overwrite verified_fields
        locked = await handle_submit_extraction(session, doc_id, [])
        assert locked.status == "accepted"
        assert locked.verified_fields == ["ref_code", "amount"]
        snap_after = session.get_snapshot(doc_id)
        assert snap_after.status == "verified"
        assert [vf.field_path for vf in snap_after.verified_fields] == ["ref_code", "amount"]
        assert snap_after.attempts == attempts_before_lock
        assert snap_after.refusal_count == refusals_before_lock

        # 4. max_tool_calls cap stops further calls without appending tool_events
        await handle_get_document(session, doc_id)
        await handle_get_document(session, doc_id)
        assert len(snap_after.tool_events) == 6
        with pytest.raises(ToolError, match="Tool call limit"):
            await handle_get_document(session, doc_id)
        assert len(snap_after.tool_events) == 6

    asyncio.run(_exercise())


def test_parse_error_logged_across_all_four_tools(tmp_path: Path) -> None:
    bad_dir = tmp_path / "corrupt_all_tools"
    bad_dir.mkdir()
    (bad_dir / "bad.pdf").write_bytes(b"INVALID_PDF")
    doc_id = hashlib.sha256(b"INVALID_PDF").hexdigest()
    manifest_path = bad_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "golden_set_id": "corrupt-v1",
                "documents": [
                    {
                        "doc_id": doc_id,
                        "doc_type": "custom_doc",
                        "mime_type": "application/pdf",
                        "file_path": "bad.pdf",
                        "page_count": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_manifest(manifest_path)
    session = BenchSession(loaded_manifest=loaded, cache_dir=tmp_path / "cache")

    async def _exercise() -> None:
        with pytest.raises(ToolError):
            await handle_get_document(session, doc_id)
        with pytest.raises(ToolError):
            await handle_get_page(session, doc_id, 1)
        with pytest.raises(ToolError):
            await handle_search_text(session, doc_id, "amount")
        with pytest.raises(ToolError):
            await handle_submit_extraction(session, doc_id, [])

    asyncio.run(_exercise())
    events = session.get_snapshot(doc_id).tool_events
    assert [e.tool_name for e in events] == [
        "get_document",
        "get_page",
        "search_text",
        "submit_extraction",
    ]
    assert all(e.accepted is False and e.reason_code == "PARSE_ERROR" for e in events)


def test_search_text_centers_long_line_snippet_and_narrows_phrase_span(tmp_path: Path) -> None:
    # Wide single line (>25 words) with unrelated early words and target phrase near the end
    wide_line = " ".join(
        [
            "Total",
            "widgets",
            "Amount",
            *[f"w{idx:02d}" for idx in range(24)],
            "Total",
            "Amount",
            "$999.00",
        ]
    )
    doc = pymupdf.open()
    page = doc.new_page(width=1800, height=792)
    page.insert_text((20, 100), wide_line, fontsize=8)
    pdf_bytes = doc.tobytes()
    doc.close()

    doc_id = hashlib.sha256(pdf_bytes).hexdigest()
    (tmp_path / f"{doc_id}.pdf").write_bytes(pdf_bytes)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "golden_set_id": "wide-v1",
                "documents": [
                    {
                        "doc_id": doc_id,
                        "doc_type": "custom_doc",
                        "mime_type": "application/pdf",
                        "file_path": f"{doc_id}.pdf",
                        "page_count": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_manifest(manifest_path)
    session = BenchSession(loaded_manifest=loaded, cache_dir=tmp_path / "cache")

    async def _exercise() -> None:
        page_out = await handle_get_page(session, doc_id, 1)
        assert len(page_out.tokens) >= 28
        res = await handle_search_text(session, doc_id, "Total Amount")
        assert len(res.matches) == 1
        hit = res.matches[0]
        # Must match ONLY the contiguous "Total Amount" phrase tokens, not earlier w0..Total/Amount
        assert len(hit.token_ids) == 2
        assert hit.token_ids == [page_out.tokens[-3].token_id, page_out.tokens[-2].token_id]
        # Snippet must be centered around the match near the end of the line
        assert "Total" in hit.snippet
        assert "$999.00" in hit.snippet
        assert "w00" not in hit.snippet

    asyncio.run(_exercise())
