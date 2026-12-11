import asyncio
import re
import time
import unicodedata
from decimal import Decimal

from core_verify.models import BBoxNorm, FieldCandidate, TokenCitation
from mcp_bench.config import MCPBenchSettings
from mcp_bench.manifest import LoadedManifest
from mcp_bench.models import (
    BillingMode,
    DocResultStatus,
    DocSessionSnapshot,
    DriverExecutionResult,
    ExpectedFieldSpec,
    ManifestDocument,
    PageTokenOut,
)
from mcp_bench.scorer import compute_bbox_iou
from mcp_bench.server import (
    BenchSession,
    handle_get_document,
    handle_get_page,
    handle_search_text,
    handle_submit_extraction,
)


def _normalize_match_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", text).casefold())


def _candidate_numeric_forms(expected: ExpectedFieldSpec) -> list[str]:
    raw_val = expected.value
    dec = Decimal(str(raw_val))
    forms: list[str] = [str(raw_val)]
    if dec == dec.to_integral_value():
        int_val = int(dec)
        forms.append(str(int_val))
        forms.append(f"{int_val:,}")
        forms.append(f"{int_val:,}.00")
        forms.append(f"{int_val}.00")
    else:
        q2 = dec.quantize(Decimal("0.01"))
        forms.append(f"{q2:,.2f}")
        forms.append(f"{q2:.2f}")
        forms.append(f"{dec:,}")
    return forms


def _first_match_for_expected(
    tokens: list[PageTokenOut],
    expected: ExpectedFieldSpec,
) -> list[PageTokenOut]:
    if not tokens:
        return []

    if expected.value_type in ("number", "currency"):
        targets = [_normalize_match_text(form) for form in _candidate_numeric_forms(expected)]
        for tok in tokens:
            tok_norm = _normalize_match_text(tok.text)
            if tok_norm in targets:
                return [tok]
        for idx in range(len(tokens) - 1):
            pair = _normalize_match_text(tokens[idx].text + tokens[idx + 1].text)
            if pair in targets:
                return [tokens[idx], tokens[idx + 1]]

    if expected.value_type == "date":
        exp_str = str(expected.value)
        parts = exp_str.split("-")
        if len(parts) == 3:
            yyyy, mm, dd = parts
            date_variants = {
                _normalize_match_text(exp_str),
                _normalize_match_text(f"{mm}/{dd}/{yyyy}"),
                _normalize_match_text(f"{dd}/{mm}/{yyyy}"),
                _normalize_match_text(f"{int(mm)}/{int(dd)}/{yyyy}"),
                _normalize_match_text(f"{int(dd)}/{int(mm)}/{yyyy}"),
            }
            for tok in tokens:
                if _normalize_match_text(tok.text) in date_variants:
                    return [tok]

    expected_words = [
        _normalize_match_text(w) for w in str(expected.value).split() if _normalize_match_text(w)
    ]
    if expected_words:
        n = len(expected_words)
        for start in range(len(tokens) - n + 1):
            window = tokens[start : start + n]
            if [_normalize_match_text(t.text) for t in window] == expected_words:
                return window

        joined_expected = "".join(expected_words)
        for start in range(len(tokens)):
            acc = ""
            chosen: list[PageTokenOut] = []
            for tok in tokens[start : start + min(8, len(tokens) - start)]:
                acc += _normalize_match_text(tok.text)
                chosen.append(tok)
                if acc == joined_expected:
                    return chosen
                if len(acc) > len(joined_expected):
                    break

    return []


def _union_bbox(tokens: list[PageTokenOut]) -> BBoxNorm:
    return (
        min(t.bbox_norm[0] for t in tokens),
        min(t.bbox_norm[1] for t in tokens),
        max(t.bbox_norm[2] for t in tokens),
        max(t.bbox_norm[3] for t in tokens),
    )


def _find_tokens_for_expected(
    tokens: list[PageTokenOut],
    expected: ExpectedFieldSpec,
) -> list[PageTokenOut]:
    """Pick the occurrence of the expected value that sits where the golden box says it is.

    The same text can appear more than once on a page (a header and a footer reference), and the
    order of OCR tokens differs between machines, so "the first match" is not deterministic.
    Choosing the occurrence with the best overlap with the golden box is.
    """
    best: list[PageTokenOut] = []
    best_iou = -1.0
    position = 0
    while position < len(tokens):
        found = _first_match_for_expected(tokens[position:], expected)
        if not found:
            break
        iou = compute_bbox_iou(_union_bbox(found), expected.bbox_norm)
        if iou > best_iou:
            best, best_iou = found, iou
        first_index = next(i for i in range(position, len(tokens)) if tokens[i] is found[0])
        position = first_index + 1
    return best


async def _run_offline_session_async(
    loaded_manifest: LoadedManifest,
    doc: ManifestDocument,
    settings: MCPBenchSettings,
) -> tuple[DocSessionSnapshot, int]:
    session = BenchSession(
        loaded_manifest=loaded_manifest,
        allowed_doc_ids=frozenset({doc.doc_id}),
        cache_dir=settings.pages_cache_dir(),
        max_refusals=settings.max_refusals,
    )
    meta = await handle_get_document(session, doc.doc_id)
    pages_by_num = {}
    for page_num in range(1, meta.page_count + 1):
        pages_by_num[page_num] = await handle_get_page(session, doc.doc_id, page_num)

    candidates: list[FieldCandidate] = []
    for field_path, spec in doc.expected_fields.items():
        page = pages_by_num.get(spec.page_num)
        matched_tokens = _find_tokens_for_expected(page.tokens, spec) if page else []
        if not matched_tokens and page is not None:
            await handle_search_text(session, doc.doc_id, str(spec.value))

        if matched_tokens:
            source_quote = " ".join(t.text for t in matched_tokens)
            citation = TokenCitation(
                page_num=spec.page_num,
                token_ids=[t.token_id for t in matched_tokens],
                source_quote=source_quote,
            )
            candidates.append(
                FieldCandidate(
                    field_path=field_path,
                    value=spec.value,
                    value_type=spec.value_type,
                    currency=spec.currency,
                    status="extracted",
                    citation=citation,
                )
            )
        else:
            candidates.append(
                FieldCandidate(
                    field_path=field_path,
                    value=None,
                    value_type=spec.value_type,
                    currency=spec.currency,
                    status="refused",
                    refusal_reason="Matching tokens not found on page",
                    citation=None,
                )
            )

    await handle_submit_extraction(session, doc.doc_id, candidates)
    snap = session.get_snapshot(doc.doc_id)
    est_tokens = sum(len(p.tokens) for p in pages_by_num.values())
    return snap, est_tokens


def execute_offline(
    loaded_manifest: LoadedManifest,
    doc: ManifestDocument,
    settings: MCPBenchSettings,
    runner_name: str,
    billing_mode: BillingMode,
    model_id: str,
) -> DriverExecutionResult:
    """Execute deterministic offline extraction against expected manifest fields."""
    started = time.monotonic()
    snap, est_tokens = asyncio.run(_run_offline_session_async(loaded_manifest, doc, settings))
    latency_ms = max(1, round((time.monotonic() - started) * 1000))
    status: DocResultStatus = "verified" if snap.status == "verified" else "refused"
    return DriverExecutionResult(
        status=status,
        client_version=f"offline-{runner_name}",
        model_id="unknown",
        billing_mode=billing_mode,
        latency_ms=latency_ms,
        input_tokens=est_tokens,
        output_tokens=len(snap.verified_fields) * 32,
        cost_usd=Decimal("0.000000"),
        session=snap,
        error_detail=None if status == "verified" else "Offline verification refused",
    )
