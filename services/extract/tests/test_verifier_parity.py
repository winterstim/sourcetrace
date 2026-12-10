"""The same candidates must verify identically in extract and in the MCP benchmark."""

import asyncio
from pathlib import Path

from core_verify import FieldCandidate, TokenCitation, verify_extraction_with_scale_guard
from extract.doc_types.base import DOC_TYPE_REGISTRY
from mcp_bench.harness import _find_tokens_for_expected
from mcp_bench.manifest import load_manifest
from mcp_bench.models import PageTokenOut
from mcp_bench.server import BenchSession, handle_get_page, handle_submit_extraction

_SEC_FILING_DOC = "71fb54cac96ce3653c11e99d297cfec7518be2b589a90c15d9d073dfd5905bd9"


def test_extract_and_mcp_bench_verify_the_same_candidates_identically(
    golden_manifest_path: Path, tmp_path: Path
) -> None:
    import extract.doc_types  # noqa: F401  (registers document types)

    loaded = load_manifest(golden_manifest_path)
    doc = next(d for d in loaded.manifest.documents if d.doc_id == _SEC_FILING_DOC)
    spec = DOC_TYPE_REGISTRY[doc.doc_type]
    extract_scale_paths = frozenset(f.field_path for f in spec.fields if f.supports_scale)
    assert extract_scale_paths
    assert set(doc.scale_fields) == extract_scale_paths & set(doc.expected_fields)

    session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=frozenset({doc.doc_id}),
        cache_dir=tmp_path / "cache",
        max_refusals=10,
    )

    async def _candidates() -> list[FieldCandidate]:
        out: list[FieldCandidate] = []
        for name, expected in doc.expected_fields.items():
            page = await handle_get_page(session, doc.doc_id, expected.page_num)
            tokens = _find_tokens_for_expected(
                [
                    PageTokenOut(token_id=t.token_id, text=t.text, bbox_norm=t.bbox_norm)
                    for t in page.tokens
                ],
                expected,
            )
            out.append(
                FieldCandidate(
                    field_path=name,
                    value=expected.value,
                    value_type=expected.value_type,
                    currency=expected.currency,
                    citation=TokenCitation(
                        page_num=expected.page_num,
                        token_ids=[t.token_id for t in tokens],
                        source_quote=" ".join(t.text for t in tokens),
                    ),
                )
            )
        return out

    candidates = asyncio.run(_candidates())
    parsed = session._parsed_docs[doc.doc_id]
    scaled = next(c for c in candidates if c.field_path in extract_scale_paths)
    candidates = [
        *candidates,
        scaled.model_copy(update={"field_path": scaled.field_path, "scale_factor": 1000}),
    ]

    for subset in (candidates[:-1], candidates):
        direct = verify_extraction_with_scale_guard(
            parsed, subset, doc.locale_hint, scale_field_paths=extract_scale_paths
        )
        fresh = BenchSession(
            loaded_manifest=loaded,
            allowed_doc_ids=frozenset({doc.doc_id}),
            cache_dir=tmp_path / "cache",
            max_refusals=10,
        )
        bench = asyncio.run(handle_submit_extraction(fresh, doc.doc_id, subset))
        assert bench.verified_fields == [v.field_path for v in direct.verified]
        assert [(f.field_path, f.reason_code) for f in bench.failures] == [
            (r.field_path, r.reason_code.value) for r in direct.rejected
        ]
