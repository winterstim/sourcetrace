import hashlib
import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from ingest_docs.models import validate_doc_id
from ingest_docs.sources.edgar import _normalize_cik
from ingest_docs.sources.synthetic import generate_synthetic_invoice
from ingest_docs.storage import atomic_write_bytes, compute_sha256


@given(
    seed=st.integers(min_value=0, max_value=100_000),
    idx=st.integers(min_value=0, max_value=11),
)
@settings(max_examples=8, deadline=None)
def test_property_synthetic_seed_determinism_and_bbox_norm_bounds(seed: int, idx: int) -> None:
    item_a = generate_synthetic_invoice(seed, idx)
    item_b = generate_synthetic_invoice(seed, idx)

    assert item_a.truth is not None
    assert item_b.truth is not None
    assert item_a.raw_bytes == item_b.raw_bytes
    assert item_a.truth.doc_id == item_b.truth.doc_id
    assert item_a.truth.model_dump() == item_b.truth.model_dump()
    assert item_a.truth.doc_id == hashlib.sha256(item_a.raw_bytes).hexdigest()

    assert item_a.truth.expected_fields
    for expected in item_a.truth.expected_fields.values():
        x0, y0, x1, y1 = expected.bbox_norm
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0
        assert expected.page_num >= 1


@given(payload=st.binary(min_size=0, max_size=4096))
@settings(max_examples=60)
def test_property_compute_sha256_determinism_and_format(payload: bytes) -> None:
    digest_a = compute_sha256(payload)
    digest_b = compute_sha256(payload)
    assert digest_a == digest_b
    assert validate_doc_id(digest_a) == digest_a


@given(
    raw_digits=st.text(alphabet="0123456789", min_size=1, max_size=10),
    leading_ws=st.text(alphabet=" \t", max_size=2),
    trailing_ws=st.text(alphabet=" \t", max_size=2),
)
@settings(max_examples=60)
def test_property_normalize_cik_10_digit_padding(
    raw_digits: str,
    leading_ws: str,
    trailing_ws: str,
) -> None:
    cik10, cik_int = _normalize_cik(f"{leading_ws}{raw_digits}{trailing_ws}")
    assert len(cik10) == 10
    assert cik10.isdigit()
    assert cik10 == raw_digits.zfill(10)
    assert cik_int == int(raw_digits)


@given(payload=st.binary(min_size=1, max_size=4096))
@settings(max_examples=40)
def test_property_atomic_write_bytes_roundtrip_and_no_tmp_leftover(payload: bytes) -> None:
    digest = compute_sha256(payload)
    with tempfile.TemporaryDirectory() as tmp_dir:
        target = Path(tmp_dir) / "artifacts" / f"{digest}.bin"
        atomic_write_bytes(target, payload, expected_sha256=digest)
        assert target.read_bytes() == payload
        assert list(target.parent.glob("*.tmp")) == []
