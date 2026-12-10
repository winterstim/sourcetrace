import asyncio
import functools
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from core_verify import (
    DocumentParseError,
    FieldCandidate,
    PageToken,
    ParsedDocument,
    ParsedPage,
    ReasonCode,
    VerifiedField,
    format_page_tokens,
    parse_document,
    union_bbox,
    validate_doc_id,
    verify_extraction_with_scale_guard,
)
from mcp_bench.files import atomic_write_text
from mcp_bench.manifest import LoadedManifest
from mcp_bench.models import (
    DocSessionSnapshot,
    DocumentMetadataOut,
    ManifestDocument,
    PageContentOut,
    PageTokenOut,
    SearchMatchOut,
    SearchTextOut,
    SubmissionFailureOut,
    SubmitExtractionOut,
    ToolEventRecord,
)

_MAX_SEARCH_MATCHES = 25
_SNIPPET_MAX_TOKENS = 20

_SERVER_INSTRUCTIONS = (
    "Use get_document, get_page, and search_text to inspect a document and locate exact "
    "token IDs (such as p1_t0012). Submit extracted fields via submit_extraction using "
    "TokenCitation(page_num, token_ids, source_quote). Do not invent values or token IDs."
)


@dataclass(slots=True)
class BenchSession:
    """In-memory state for an MCP benchmark server session."""

    loaded_manifest: LoadedManifest
    allowed_doc_ids: frozenset[str] | None = None
    render_png_dir: Path | None = None
    cache_dir: Path | None = None
    max_refusals: int = 3
    max_tool_calls: int = 100
    state_file: Path | None = None
    _parsed_docs: dict[str, ParsedDocument] = field(default_factory=dict)
    _doc_states: dict[str, DocSessionSnapshot] = field(default_factory=dict)
    _doc_locks: dict[str, asyncio.Lock] = field(default_factory=dict)

    def get_snapshot(self, doc_id: str) -> DocSessionSnapshot:
        """Return or initialize the session snapshot for doc_id."""
        snap = self._doc_states.get(doc_id)
        if snap is None:
            snap = DocSessionSnapshot(
                doc_id=doc_id,
                status="pending",
                attempts=0,
                refusal_count=0,
                total_submitted_candidates=0,
                total_verified_candidates=0,
            )
            self._doc_states[doc_id] = snap
        return snap

    def persist_state(self, doc_id: str) -> None:
        """Atomically persist the doc session snapshot to state_file when configured."""
        if self.state_file is None:
            return
        snap = self.get_snapshot(doc_id)
        try:
            atomic_write_text(self.state_file, snap.model_dump_json(indent=2))
        except OSError as exc:
            raise ToolError(f"Failed to persist session state for document {doc_id}") from exc


def _require_manifest_doc(session: BenchSession, doc_id: str) -> ManifestDocument:
    try:
        validated_id = validate_doc_id(doc_id)
    except DocumentParseError as exc:
        raise ToolError(str(exc)) from exc

    if session.allowed_doc_ids is not None and validated_id not in session.allowed_doc_ids:
        raise ToolError(f"Document {validated_id} is not accessible in this session")

    doc = session.loaded_manifest.docs_by_id.get(validated_id)
    if doc is None:
        raise ToolError(f"Unknown doc_id: {validated_id}")
    return doc


def _require_doc_within_budget(session: BenchSession, doc_id: str) -> ManifestDocument:
    doc = _require_manifest_doc(session, doc_id)
    snap = session.get_snapshot(doc.doc_id)
    if len(snap.tool_events) >= session.max_tool_calls:
        raise ToolError(
            f"Tool call limit ({session.max_tool_calls}) reached for document {doc.doc_id}"
        )
    return doc


async def _get_or_parse_doc(session: BenchSession, doc_id: str) -> ParsedDocument:
    cached = session._parsed_docs.get(doc_id)
    if cached is not None:
        return cached
    source_bytes = session.loaded_manifest.doc_bytes[doc_id]
    suffix = session.loaded_manifest.doc_paths[doc_id].suffix

    def parse_snapshot() -> ParsedDocument:
        with tempfile.TemporaryDirectory(prefix="mcp_bench_source_") as tmp:
            file_path = Path(tmp) / ("source" + suffix)
            file_path.write_bytes(source_bytes)
            return parse_document(file_path, doc_id, session.render_png_dir, session.cache_dir)

    try:
        parsed = await asyncio.to_thread(parse_snapshot)
    except (DocumentParseError, OSError) as exc:
        raise ToolError(
            f"Failed to parse document {doc_id}: document unreadable or invalid"
        ) from exc
    session._parsed_docs[doc_id] = parsed
    return parsed


def _record_tool_event(
    session: BenchSession,
    doc_id: str,
    *,
    tool_name: str,
    accepted: bool | None,
    reason_code: str | None,
    started_mono: float,
) -> None:
    snap = session.get_snapshot(doc_id)
    elapsed_ms = max(0, round((time.monotonic() - started_mono) * 1000))
    snap.tool_events.append(
        ToolEventRecord(
            seq=len(snap.tool_events) + 1,
            tool_name=tool_name,
            accepted=accepted,
            reason_code=reason_code,
            duration_ms=elapsed_ms,
        )
    )
    session.persist_state(doc_id)


async def _parse_doc_with_event(
    session: BenchSession,
    doc_id: str,
    *,
    tool_name: str,
    started_mono: float,
) -> ParsedDocument:
    try:
        return await _get_or_parse_doc(session, doc_id)
    except ToolError:
        _record_tool_event(
            session,
            doc_id,
            tool_name=tool_name,
            accepted=False,
            reason_code="PARSE_ERROR",
            started_mono=started_mono,
        )
        raise


def _group_page_lines(page: ParsedPage) -> list[list[PageToken]]:
    if not page.tokens:
        return []
    lines: list[list[PageToken]] = []
    current_line: list[PageToken] = []
    prev_cy: float | None = None
    prev_h = 0.0
    for token in page.tokens:
        _, y0, _, y1 = token.bbox_norm
        cy = (y0 + y1) * 0.5
        h = y1 - y0
        if prev_cy is not None and abs(cy - prev_cy) > max(prev_h, h) * 0.6:
            lines.append(current_line)
            current_line = [token]
        else:
            current_line.append(token)
        prev_cy = cy
        prev_h = h
    if current_line:
        lines.append(current_line)
    return lines


def _centered_snippet(line_tokens: list[PageToken], first_idx: int, last_idx: int) -> str:
    total = len(line_tokens)
    if total <= _SNIPPET_MAX_TOKENS:
        win_start, win_end = 0, total
    else:
        span_len = last_idx - first_idx + 1
        if span_len >= _SNIPPET_MAX_TOKENS:
            win_start = first_idx
            win_end = first_idx + _SNIPPET_MAX_TOKENS
        else:
            pad = (_SNIPPET_MAX_TOKENS - span_len) // 2
            win_start = max(0, first_idx - pad)
            win_end = win_start + _SNIPPET_MAX_TOKENS
            if win_end > total:
                win_end = total
                win_start = max(0, win_end - _SNIPPET_MAX_TOKENS)
    return " ".join(f"[{t.token_id}]{t.text}" for t in line_tokens[win_start:win_end])


def _search_page(page: ParsedPage, norm_query: str) -> list[SearchMatchOut]:
    matches: list[SearchMatchOut] = []
    seen_spans: set[tuple[str, ...]] = set()
    lines = _group_page_lines(page)

    for line_tokens in lines:
        lowered_texts = [t.text.casefold() for t in line_tokens]
        char_spans: list[tuple[int, int]] = []
        cursor = 0
        for txt in lowered_texts:
            start = cursor
            end = start + len(txt)
            char_spans.append((start, end))
            cursor = end + 1

        line_str = " ".join(lowered_texts)
        pos = line_str.find(norm_query)
        while pos != -1:
            m_start = pos
            m_end = pos + len(norm_query)
            matched_indices = [
                idx
                for idx, (t_start, t_end) in enumerate(char_spans)
                if t_end > m_start and t_start < m_end
            ]
            if matched_indices:
                matched_tokens = [line_tokens[idx] for idx in matched_indices]
                span_key = tuple(t.token_id for t in matched_tokens)
                if span_key not in seen_spans:
                    seen_spans.add(span_key)
                    snippet = _centered_snippet(
                        line_tokens, matched_indices[0], matched_indices[-1]
                    )
                    matches.append(
                        SearchMatchOut(
                            page_num=page.page_num,
                            token_id=matched_tokens[0].token_id,
                            token_ids=list(span_key),
                            snippet=snippet,
                            bbox_norm=union_bbox([t.bbox_norm for t in matched_tokens]),
                        )
                    )
            pos = line_str.find(norm_query, pos + 1)
    return matches


async def _unlocked_handle_get_document(session: BenchSession, doc_id: str) -> DocumentMetadataOut:
    """Return metadata for a benchmark document without exposing host filesystem paths."""
    started = time.monotonic()
    doc = _require_doc_within_budget(session, doc_id)
    parsed = await _parse_doc_with_event(
        session,
        doc.doc_id,
        tool_name="get_document",
        started_mono=started,
    )

    _record_tool_event(
        session,
        doc.doc_id,
        tool_name="get_document",
        accepted=True,
        reason_code=None,
        started_mono=started,
    )
    return DocumentMetadataOut(
        doc_id=doc.doc_id,
        doc_type=doc.doc_type,
        page_count=parsed.page_count,
        locale_hint=doc.locale_hint,
    )


async def _unlocked_handle_get_page(
    session: BenchSession, doc_id: str, page_num: int
) -> PageContentOut:
    """Return token-indexed text, dimensions, safe image filename, and tables for one page."""
    started = time.monotonic()
    doc = _require_doc_within_budget(session, doc_id)
    parsed = await _parse_doc_with_event(
        session,
        doc.doc_id,
        tool_name="get_page",
        started_mono=started,
    )

    if page_num < 1 or page_num > parsed.page_count:
        _record_tool_event(
            session,
            doc.doc_id,
            tool_name="get_page",
            accepted=False,
            reason_code="PAGE_OUT_OF_RANGE",
            started_mono=started,
        )
        raise ToolError(f"page_num {page_num} out of range 1..{parsed.page_count}")

    page = parsed.pages[page_num - 1]
    image_filename = Path(page.image_path).name if page.image_path else None
    formatted_text = format_page_tokens(page)

    _record_tool_event(
        session,
        doc.doc_id,
        tool_name="get_page",
        accepted=True,
        reason_code=None,
        started_mono=started,
    )
    return PageContentOut(
        doc_id=doc.doc_id,
        page_num=page.page_num,
        width_pt=page.width_pt,
        height_pt=page.height_pt,
        rotation_applied=page.rotation_applied,
        ocr_used=page.ocr_used,
        image_filename=image_filename,
        text=formatted_text,
        tokens=[
            PageTokenOut(token_id=t.token_id, text=t.text, bbox_norm=t.bbox_norm)
            for t in page.tokens
        ],
        tables=page.tables,
    )


async def _unlocked_handle_search_text(
    session: BenchSession, doc_id: str, query: str
) -> SearchTextOut:
    """Search parsed page tokens for a query string and return matching spans and bounding boxes."""
    started = time.monotonic()
    doc = _require_doc_within_budget(session, doc_id)
    cleaned_query = " ".join(query.split()).casefold()
    if not cleaned_query:
        _record_tool_event(
            session,
            doc.doc_id,
            tool_name="search_text",
            accepted=False,
            reason_code="EMPTY_QUERY",
            started_mono=started,
        )
        raise ToolError("query must not be empty")

    parsed = await _parse_doc_with_event(
        session,
        doc.doc_id,
        tool_name="search_text",
        started_mono=started,
    )
    hits: list[SearchMatchOut] = []
    for page in parsed.pages:
        hits.extend(_search_page(page, cleaned_query))
        if len(hits) >= _MAX_SEARCH_MATCHES:
            hits = hits[:_MAX_SEARCH_MATCHES]
            break

    _record_tool_event(
        session,
        doc.doc_id,
        tool_name="search_text",
        accepted=True,
        reason_code=None,
        started_mono=started,
    )
    return SearchTextOut(matches=hits)


def _record_submission_refusal(
    session: BenchSession,
    doc_id: str,
    *,
    failures: list[SubmissionFailureOut],
    verified_field_names: list[str],
    default_reason_code: str,
    started_mono: float,
) -> SubmitExtractionOut:
    snap = session.get_snapshot(doc_id)
    snap.refusal_count += 1
    snap.last_failures = failures
    if snap.refusal_count > session.max_refusals:
        snap.status = "refused"
        _record_tool_event(
            session,
            doc_id,
            tool_name="submit_extraction",
            accepted=False,
            reason_code="REFUSAL_LIMIT_REACHED",
            started_mono=started_mono,
        )
        return SubmitExtractionOut(
            status="refused_limit_reached",
            verified_fields=verified_field_names,
            failures=failures,
            refusal_count=snap.refusal_count,
            remaining_attempts=0,
        )

    _record_tool_event(
        session,
        doc_id,
        tool_name="submit_extraction",
        accepted=False,
        reason_code=default_reason_code,
        started_mono=started_mono,
    )
    return SubmitExtractionOut(
        status="refused",
        verified_fields=verified_field_names,
        failures=failures,
        refusal_count=snap.refusal_count,
        remaining_attempts=max(0, session.max_refusals - snap.refusal_count),
    )


async def _unlocked_handle_submit_extraction(
    session: BenchSession,
    doc_id: str,
    fields: list[FieldCandidate],
) -> SubmitExtractionOut:
    """Verify submitted FieldCandidate list deterministically via core_verify with refusal cap."""
    started = time.monotonic()
    doc = _require_doc_within_budget(session, doc_id)
    snap = session.get_snapshot(doc.doc_id)

    if snap.status == "verified":
        _record_tool_event(
            session,
            doc.doc_id,
            tool_name="submit_extraction",
            accepted=False,
            reason_code="ALREADY_VERIFIED",
            started_mono=started,
        )
        return SubmitExtractionOut(
            status="accepted",
            verified_fields=[vf.field_path for vf in snap.verified_fields],
            failures=[],
            refusal_count=snap.refusal_count,
            remaining_attempts=0,
        )

    if snap.status == "refused":
        _record_tool_event(
            session,
            doc.doc_id,
            tool_name="submit_extraction",
            accepted=False,
            reason_code="REFUSAL_LIMIT_REACHED",
            started_mono=started,
        )
        return SubmitExtractionOut(
            status="refused_limit_reached",
            verified_fields=[],
            failures=list(snap.last_failures),
            refusal_count=snap.refusal_count,
            remaining_attempts=0,
        )

    parsed = await _parse_doc_with_event(
        session,
        doc.doc_id,
        tool_name="submit_extraction",
        started_mono=started,
    )
    snap.attempts += 1

    if not fields:
        failures = [
            SubmissionFailureOut(
                field_path="<submission>",
                reason_code=ReasonCode.SCHEMA_INVALID.value,
                detail="fields must contain at least one FieldCandidate",
            )
        ]
        return _record_submission_refusal(
            session,
            doc.doc_id,
            failures=failures,
            verified_field_names=[],
            default_reason_code=ReasonCode.SCHEMA_INVALID.value,
            started_mono=started,
        )

    report = await asyncio.to_thread(
        functools.partial(
            verify_extraction_with_scale_guard,
            parsed,
            fields,
            doc.locale_hint,
            scale_field_paths=doc.scale_fields,
        )
    )
    snap.total_submitted_candidates += len(fields)
    snap.total_verified_candidates += len(report.verified)

    merged_by_path: dict[str, VerifiedField] = {vf.field_path: vf for vf in snap.verified_fields}
    for vf in report.verified:
        merged_by_path[vf.field_path] = vf
    snap.verified_fields = list(merged_by_path.values())
    accumulated_names = [vf.field_path for vf in snap.verified_fields]

    if report.rejected:
        failures = [
            SubmissionFailureOut(
                field_path=rej.field_path,
                reason_code=rej.reason_code.value,
                detail=rej.reason_detail,
            )
            for rej in report.rejected
        ]
        return _record_submission_refusal(
            session,
            doc.doc_id,
            failures=failures,
            verified_field_names=accumulated_names,
            default_reason_code=failures[0].reason_code,
            started_mono=started,
        )

    snap.status = "verified"
    snap.last_failures = []
    _record_tool_event(
        session,
        doc.doc_id,
        tool_name="submit_extraction",
        accepted=True,
        reason_code=None,
        started_mono=started,
    )
    return SubmitExtractionOut(
        status="accepted",
        verified_fields=accumulated_names,
        failures=[],
        refusal_count=snap.refusal_count,
        remaining_attempts=max(0, session.max_refusals - snap.refusal_count),
    )


async def handle_get_document(session: BenchSession, doc_id: str) -> DocumentMetadataOut:
    _require_manifest_doc(session, doc_id)
    async with session._doc_locks.setdefault(doc_id, asyncio.Lock()):
        return await _unlocked_handle_get_document(session, doc_id)


async def handle_get_page(session: BenchSession, doc_id: str, page_num: int) -> PageContentOut:
    _require_manifest_doc(session, doc_id)
    async with session._doc_locks.setdefault(doc_id, asyncio.Lock()):
        return await _unlocked_handle_get_page(session, doc_id, page_num)


async def handle_search_text(session: BenchSession, doc_id: str, query: str) -> SearchTextOut:
    _require_manifest_doc(session, doc_id)
    async with session._doc_locks.setdefault(doc_id, asyncio.Lock()):
        return await _unlocked_handle_search_text(session, doc_id, query)


async def handle_submit_extraction(
    session: BenchSession,
    doc_id: str,
    fields: list[FieldCandidate],
) -> SubmitExtractionOut:
    _require_manifest_doc(session, doc_id)
    async with session._doc_locks.setdefault(doc_id, asyncio.Lock()):
        return await _unlocked_handle_submit_extraction(session, doc_id, fields)


def create_mcp_server(session: BenchSession) -> MCPServer:
    """Create a configured MCPServer v2 exposing the four benchmark extraction tools."""
    server = MCPServer(
        name="mcp-bench",
        instructions=_SERVER_INSTRUCTIONS,
    )

    @server.tool()
    async def get_document(doc_id: str) -> DocumentMetadataOut:
        """Fetch document metadata (doc_type, page_count, locale_hint) for doc_id."""
        return await handle_get_document(session, doc_id)

    @server.tool()
    async def get_page(doc_id: str, page_num: int) -> PageContentOut:
        """Fetch token-indexed line text ([p1_t0000]word), token coordinates, and tables."""
        return await handle_get_page(session, doc_id, page_num)

    @server.tool()
    async def search_text(doc_id: str, query: str) -> SearchTextOut:
        """Search a document for matching text lines and return token IDs and bounding boxes."""
        return await handle_search_text(session, doc_id, query)

    @server.tool()
    async def submit_extraction(
        doc_id: str,
        fields: list[FieldCandidate],
    ) -> SubmitExtractionOut:
        """Submit fields with TokenCitation(page_num, token_ids, source_quote) for verification."""
        return await handle_submit_extraction(session, doc_id, fields)

    return server


def run_stdio_server(session: BenchSession) -> None:
    """Run the benchmark MCP server over stdio transport."""
    server = create_mcp_server(session)
    server.run(transport="stdio")
