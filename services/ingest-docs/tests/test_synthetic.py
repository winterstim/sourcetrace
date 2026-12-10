import io
import re
from pathlib import Path

import pytest
from pydantic import SecretStr

from core_verify import parse_document
from ingest_docs.config import IngestDocsSettings
from ingest_docs.models import SourceRequest
from ingest_docs.sources.synthetic import fetch_synthetic_batch, generate_synthetic_invoice
from sourcetrace_platform.logging import configure_logging

_DISALLOWED_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@(?![A-Za-z0-9.-]*\.example\.test\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def _boxes_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    pad: float = 0.015,
) -> bool:
    ix0 = max(a[0] - pad, b[0])
    iy0 = max(a[1] - pad, b[1])
    ix1 = min(a[2] + pad, b[2])
    iy1 = min(a[3] + pad, b[3])
    return ix1 > ix0 and iy1 > iy0


def test_synthetic_determinism_variety_and_upright_bboxes(tmp_path: Path) -> None:
    secret_ua = "PrivateAgentSentinel/9.9 secret-ua@internal.invalid"
    log_stream = io.StringIO()
    settings = IngestDocsSettings(
        env="local",
        database_url=SecretStr("postgres://postgres:postgres@localhost:5432/unused_test"),
        data_dir=tmp_path / "data",
        sec_user_agent=SecretStr(secret_ua),
    )
    logger = configure_logging("ingest_docs.synthetic_test", settings, stream=log_stream)

    req = SourceRequest(seed=42, synthetic_count=5)
    batch1 = fetch_synthetic_batch(req, settings, logger)
    batch2 = fetch_synthetic_batch(req, settings, logger)

    assert len(batch1.items) == 5
    assert [it.truth.doc_id for it in batch1.items if it.truth] == [
        it.truth.doc_id for it in batch2.items if it.truth
    ]
    assert [it.raw_bytes for it in batch1.items] == [it.raw_bytes for it in batch2.items]

    templates = {it.template_id for it in batch1.items}
    currencies = {it.truth.currency for it in batch1.items if it.truth}
    date_formats = {it.truth.date_format for it in batch1.items if it.truth}
    locales = {it.locale_hint for it in batch1.items}
    rotations = {it.truth.degradation.rotation_deg for it in batch1.items if it.truth}
    sigmas = {it.truth.degradation.noise_sigma for it in batch1.items if it.truth}

    assert templates == {"classic_services", "modern_grid", "eu_vat_compact"}
    assert currencies == {"USD", "EUR", "GBP"}
    assert date_formats == {"MM/DD/YYYY", "DD/MM/YYYY", "YYYY-MM-DD"}
    assert locales == {"en_US", "en_GB", "de_DE"}
    assert any(r != 0 for r in rotations)
    assert all(s > 0.0 for s in sigmas)

    cache_dir = tmp_path / "cache"
    for idx, item in enumerate(batch1.items):
        assert item.truth is not None
        pdf_path = tmp_path / f"syn_{idx}.pdf"
        pdf_path.write_bytes(item.raw_bytes)
        parsed = parse_document(pdf_path, item.truth.doc_id, cache_dir=cache_dir)

        for field_name, expected in item.truth.expected_fields.items():
            page = parsed.pages[expected.page_num - 1]
            hits = [tok for tok in page.tokens if _boxes_overlap(expected.bbox_norm, tok.bbox_norm)]
            assert hits, f"Expected field {field_name} missed upright OCR tokens on doc {idx}"

            page_text_combined = page.text
            assert secret_ua not in page_text_combined
            assert not _DISALLOWED_EMAIL_RE.search(page_text_combined)

        truth_json = item.truth.model_dump_json()
        assert secret_ua not in truth_json
        assert not _DISALLOWED_EMAIL_RE.search(truth_json)

    logs_text = log_stream.getvalue()
    assert secret_ua not in logs_text


def test_synthetic_rejects_negative_count(tmp_path: Path) -> None:
    settings = IngestDocsSettings(
        env="ci",
        database_url=SecretStr("postgres://postgres:postgres@localhost:5432/unused_test"),
        data_dir=tmp_path / "data",
    )
    logger = configure_logging("ingest_docs.synthetic_test", settings)
    with pytest.raises(ValueError, match="synthetic_count"):
        fetch_synthetic_batch(SourceRequest(seed=42, synthetic_count=-1), settings, logger)


def test_synthetic_post_rotation_upright_bboxes_all_rotations(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    seen_rotations: set[int] = set()

    for idx in range(4):
        item = generate_synthetic_invoice(101, idx)
        assert item.truth is not None
        seen_rotations.add(item.truth.degradation.rotation_deg)

        pdf_path = tmp_path / f"rot_{idx}.pdf"
        pdf_path.write_bytes(item.raw_bytes)
        parsed = parse_document(pdf_path, item.truth.doc_id, cache_dir=cache_dir)

        for field_name, expected in item.truth.expected_fields.items():
            page = parsed.pages[expected.page_num - 1]
            for tok in page.tokens:
                x0, y0, x1, y1 = tok.bbox_norm
                assert 0.0 <= x0 < x1 <= 1.0
                assert 0.0 <= y0 < y1 <= 1.0

            hits = [tok for tok in page.tokens if _boxes_overlap(expected.bbox_norm, tok.bbox_norm)]
            assert hits, f"Rotation {item.truth.degradation.rotation_deg} missed field {field_name}"
            if field_name in ("invoice_number", "currency"):
                joined_hits = " ".join(tok.text for tok in hits)
                assert str(expected.value) in joined_hits, (
                    f"Expected {expected.value!r} in upright OCR tokens {joined_hits!r} "
                    f"for rotation {item.truth.degradation.rotation_deg}"
                )

        # Every email present in synthetic text must use .example.test only
        all_text = "\n".join(page.text for page in parsed.pages)
        emails = _EMAIL_RE.findall(all_text)
        assert emails, "Expected synthetic invoice to include a fictional .example.test email"
        assert all(email.endswith(".example.test") for email in emails)

    assert seen_rotations == {0, 90, 180, 270}
