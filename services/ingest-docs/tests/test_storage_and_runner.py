import hashlib
import json
import shutil
from datetime import date
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import respx

from ingest_docs.__main__ import _parse_ciks, main
from ingest_docs.config import IngestDocsSettings
from ingest_docs.models import IngestManifest, QuarantineRecord, SourceItem
from ingest_docs.runner import _collect_source_items, run_ingest
from ingest_docs.sources import normalize_source_name
from ingest_docs.sources.synthetic import generate_synthetic_invoice
from ingest_docs.storage import (
    MAX_HTML_BYTES,
    MAX_PDF_BYTES,
    _resolve_contained_path,
    atomic_write_bytes,
    compute_sha256,
    quarantine_payload,
    validate_document_bytes,
)
from ingest_docs.watchlist import load_watchlist_ciks
from sourcetrace_platform.db import get_connection


def test_rerun_idempotency_postgres_and_manifests(clean_ingest_env: IngestDocsSettings) -> None:
    r1 = run_ingest("synthetic", seed=42, synthetic_count=3, settings=clean_ingest_env)
    assert r1.status == "completed"
    assert r1.docs_attempted == 3
    assert r1.docs_ingested == 3
    assert r1.docs_skipped_duplicate == 0
    assert r1.docs_failed == 0
    assert r1.manifest_path is not None and Path(r1.manifest_path).exists()
    assert r1.latest_manifest_path is not None and Path(r1.latest_manifest_path).exists()

    latest_manifest = IngestManifest.model_validate_json(
        Path(r1.latest_manifest_path).read_text(encoding="utf-8")
    )
    assert latest_manifest.run_id == r1.run_id
    assert len(latest_manifest.documents) == 3

    ingest_root = clean_ingest_env.ingest_root()
    for doc in latest_manifest.documents:
        assert (ingest_root / doc.file_path).exists()
        assert doc.ground_truth_path is not None
        assert (ingest_root / doc.ground_truth_path).exists()

    r2 = run_ingest("synthetic", seed=42, synthetic_count=3, settings=clean_ingest_env)
    assert r2.status == "completed"
    assert r2.docs_attempted == 3
    assert r2.docs_ingested == 0
    assert r2.docs_skipped_duplicate == 3
    assert r2.docs_failed == 0

    with get_connection("ingest_docs", settings=clean_ingest_env) as conn:
        doc_count = conn.execute("SELECT COUNT(*) FROM ingest_docs.documents").fetchone()
        assert doc_count is not None and doc_count[0] == 3

        r1_outcomes = conn.execute(
            "SELECT outcome FROM ingest_docs.run_documents WHERE run_id = %s",
            (r1.run_id,),
        ).fetchall()
        assert [row[0] for row in r1_outcomes] == ["inserted", "inserted", "inserted"]

        r2_outcomes = conn.execute(
            "SELECT outcome FROM ingest_docs.run_documents WHERE run_id = %s",
            (r2.run_id,),
        ).fetchall()
        assert [row[0] for row in r2_outcomes] == ["deduplicated", "deduplicated", "deduplicated"]


def test_partial_run_quarantines_corrupt_pdf_and_bad_html(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    valid_1 = generate_synthetic_invoice(42, 0)
    valid_2 = generate_synthetic_invoice(42, 1)
    corrupt_pdf = SourceItem(
        doc_type="sec_filing",
        mime_type="application/pdf",
        raw_bytes=b"%PDF-1.4\nnot a valid xref or trailer",
        source_uri="https://www.sec.gov/Archives/edgar/data/1/bad.pdf",
        filename="bad_exhibit.pdf",
        relative_dir="edgar/0000000001/0000000001-26-000001",
    )
    corrupt_html = SourceItem(
        doc_type="sec_filing",
        mime_type="text/html",
        raw_bytes=b"\xff\xfe\xfd",
        source_uri="https://www.sec.gov/Archives/edgar/data/1/bad.htm",
        filename="bad_filing.htm",
        relative_dir="edgar/0000000001/0000000001-26-000001",
    )

    result = run_ingest(
        "synthetic",
        seed=42,
        synthetic_count=0,
        settings=clean_ingest_env,
        extra_items=(valid_1, corrupt_pdf, corrupt_html, valid_2),
    )

    assert result.status == "partial"
    assert result.docs_attempted == 4
    assert result.docs_ingested == 2
    assert result.docs_failed == 2

    q_dir = clean_ingest_env.ingest_root() / "quarantine" / str(result.run_id)
    pdf_err = q_dir / "bad_exhibit.pdf.err.json"
    html_err = q_dir / "bad_filing.htm.err.json"
    assert pdf_err.exists()
    assert html_err.exists()

    q_rec = QuarantineRecord.model_validate_json(pdf_err.read_text(encoding="utf-8"))
    assert q_rec.run_id == result.run_id
    assert q_rec.error_type == "ValueError"

    with get_connection("ingest_docs", settings=clean_ingest_env) as conn:
        run_row = conn.execute(
            "SELECT status, docs_attempted, docs_ingested, docs_failed "
            "FROM ingest_docs.ingest_runs WHERE run_id = %s",
            (result.run_id,),
        ).fetchone()
        assert run_row == ("partial", 4, 2, 2)


def test_all_failed_run_marks_failed(clean_ingest_env: IngestDocsSettings) -> None:
    corrupt_pdf = SourceItem(
        doc_type="sec_filing",
        mime_type="application/pdf",
        raw_bytes=b"NOT_A_PDF",
        source_uri="https://www.sec.gov/Archives/edgar/data/1/corrupt.pdf",
        filename="corrupt.pdf",
        relative_dir="edgar/0000000001/0000000001-26-000099",
    )
    result = run_ingest(
        "synthetic",
        seed=42,
        synthetic_count=0,
        settings=clean_ingest_env,
        extra_items=(corrupt_pdf,),
    )
    assert result.status == "failed"
    assert result.docs_ingested == 0
    assert result.docs_failed == 1

    with get_connection("ingest_docs", settings=clean_ingest_env) as conn:
        ingest_row = conn.execute(
            "SELECT status FROM ingest_docs.ingest_runs WHERE run_id = %s",
            (result.run_id,),
        ).fetchone()
        assert ingest_row == ("failed",)
        ledger_row = conn.execute(
            "SELECT status FROM platform.pipeline_runs WHERE run_id = %s",
            (result.run_id,),
        ).fetchone()
        assert ledger_row == ("failed",)


def test_dry_run_writes_nothing_and_cli_succeeds(
    clean_ingest_env: IngestDocsSettings,
    capsys: pytest.CaptureFixture[str],
) -> None:
    extra_valid = generate_synthetic_invoice(99, 0)
    res = run_ingest(
        "synthetic",
        seed=42,
        synthetic_count=1,
        dry_run=True,
        settings=clean_ingest_env,
        extra_items=(extra_valid,),
    )
    assert res.dry_run is True
    assert res.status == "completed"
    assert res.docs_ingested == 2
    assert res.manifest_path is None
    assert not clean_ingest_env.ingest_root().exists()

    with get_connection("ingest_docs", settings=clean_ingest_env) as conn:
        count_row = conn.execute("SELECT COUNT(*) FROM ingest_docs.ingest_runs").fetchone()
        assert count_row is not None and count_row[0] == 0

    exit_code = main(["run", "--source", "synthetic", "--seed", "42", "--synthetic-count", "2"])
    assert exit_code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["status"] == "completed"
    assert payload["docs_ingested"] == 2


def test_unit_sha256_and_atomic_write_bytes(tmp_path: Path) -> None:
    payload = b"deterministic document payload"
    expected_digest = hashlib.sha256(payload).hexdigest()
    assert compute_sha256(payload) == expected_digest
    assert compute_sha256(payload) == compute_sha256(payload)

    target = tmp_path / "nested" / f"{expected_digest}.pdf"
    atomic_write_bytes(target, payload, expected_sha256=expected_digest)
    assert target.read_bytes() == payload
    assert list(target.parent.glob("*.tmp")) == []

    updated = b"updated atomic payload"
    atomic_write_bytes(target, updated, expected_sha256=compute_sha256(updated))
    assert target.read_bytes() == updated
    assert list(target.parent.glob("*.tmp")) == []

    bad_target = tmp_path / "nested" / "mismatch.pdf"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        atomic_write_bytes(bad_target, b"abc", expected_sha256="0" * 64)
    assert not bad_target.exists()
    assert list(bad_target.parent.glob("*.tmp")) == []


def test_unit_validate_document_bytes_error_branches() -> None:
    valid_syn = generate_synthetic_invoice(42, 1)  # 2-page PDF
    assert validate_document_bytes(valid_syn) == 2

    valid_html = SourceItem(
        doc_type="sec_filing",
        mime_type="text/html",
        raw_bytes=b"<html><body>10-K</body></html>",
        source_uri="https://www.sec.gov/Archives/edgar/data/1/a.htm",
        filename="a.htm",
        relative_dir="edgar/0000000001/0000000001-26-000001",
    )
    assert validate_document_bytes(valid_html) == 1

    bad_cases: list[tuple[SourceItem, str]] = [
        (
            SourceItem(
                doc_type="sec_filing",
                mime_type="application/pdf",
                raw_bytes=b"",
                source_uri="https://www.sec.gov/empty.pdf",
                filename="empty.pdf",
                relative_dir="edgar/0000000001/0000000001-26-000001",
            ),
            "empty",
        ),
        (
            SourceItem(
                doc_type="sec_filing",
                mime_type="text/html",
                raw_bytes=b"",
                source_uri="https://www.sec.gov/empty.htm",
                filename="empty.htm",
                relative_dir="edgar/0000000001/0000000001-26-000001",
            ),
            "empty",
        ),
        (
            SourceItem(
                doc_type="sec_filing",
                mime_type="text/html",
                raw_bytes=b"   \n\t  ",
                source_uri="https://www.sec.gov/blank.htm",
                filename="blank.htm",
                relative_dir="edgar/0000000001/0000000001-26-000001",
            ),
            "empty after stripping",
        ),
        (
            SourceItem(
                doc_type="sec_filing",
                mime_type="text/html",
                raw_bytes=b"\xff\xfe\xfd",
                source_uri="https://www.sec.gov/badutf8.htm",
                filename="badutf8.htm",
                relative_dir="edgar/0000000001/0000000001-26-000001",
            ),
            "UTF-8",
        ),
        (
            SourceItem(
                doc_type="sec_filing",
                mime_type="application/pdf",
                raw_bytes=b"NOT_A_PDF",
                source_uri="https://www.sec.gov/badheader.pdf",
                filename="badheader.pdf",
                relative_dir="edgar/0000000001/0000000001-26-000001",
            ),
            "Invalid PDF header",
        ),
        (
            SourceItem(
                doc_type="sec_filing",
                mime_type="application/pdf",
                raw_bytes=b"%PDF-1.4\ntruncated",
                source_uri="https://www.sec.gov/truncated.pdf",
                filename="truncated.pdf",
                relative_dir="edgar/0000000001/0000000001-26-000001",
            ),
            "PDF",
        ),
    ]
    for bad_item, err_pattern in bad_cases:
        with pytest.raises(ValueError, match=err_pattern):
            validate_document_bytes(bad_item)


def test_unit_quarantine_payload_and_cli_helpers(tmp_path: Path) -> None:
    run_id = uuid4()
    item = SourceItem(
        doc_type="sec_filing",
        mime_type="application/pdf",
        raw_bytes=b"",
        source_uri="https://www.sec.gov/Archives/edgar/data/1/zero.pdf",
        filename="../../nested/zero.pdf",
        relative_dir="edgar/0000000001/0000000001-26-000001",
    )
    q_path = quarantine_payload(tmp_path, run_id, item, ValueError("Document payload is empty"))
    assert q_path == tmp_path / "quarantine" / str(run_id) / "zero.pdf.err.json"
    assert q_path.exists()
    assert list(q_path.parent.glob("*.tmp")) == []

    record = QuarantineRecord.model_validate_json(q_path.read_text(encoding="utf-8"))
    assert record.run_id == run_id
    assert record.filename == "zero.pdf"
    assert record.byte_size == 0
    assert record.error_type == "ValueError"
    assert "empty" in record.error_detail

    assert normalize_source_name("synthetic") == "synthetic_invoice"
    assert normalize_source_name("edgar") == "edgar"
    assert callable(_collect_source_items)

    assert _parse_ciks(["320193, 789019", "1018724"]) == ("320193", "789019", "1018724")

    with pytest.raises(ValueError, match="escapes"):
        _resolve_contained_path(tmp_path, "../../etc/passwd")

    oversized_html = SourceItem(
        doc_type="sec_filing",
        mime_type="text/html",
        raw_bytes=b"a" * (MAX_HTML_BYTES + 1),
        source_uri="https://www.sec.gov/huge.htm",
        filename="huge.htm",
        relative_dir="edgar/0000000001/0000000001-26-000001",
    )
    with pytest.raises(ValueError, match="byte limit"):
        validate_document_bytes(oversized_html)

    oversized_pdf = SourceItem(
        doc_type="sec_filing",
        mime_type="application/pdf",
        raw_bytes=b"%PDF-1.4" + b"0" * MAX_PDF_BYTES,
        source_uri="https://www.sec.gov/huge.pdf",
        filename="huge.pdf",
        relative_dir="edgar/0000000001/0000000001-26-000001",
    )
    with pytest.raises(ValueError, match="byte limit"):
        validate_document_bytes(oversized_pdf)


def test_unit_cli_dry_run_and_failed_exit_code(
    clean_ingest_env: IngestDocsSettings,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        [
            "run",
            "--source",
            "synthetic",
            "--seed",
            "42",
            "--synthetic-count",
            "2",
            "--dry-run",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["dry_run"] is True
    assert payload["status"] == "completed"
    assert payload["docs_ingested"] == 2
    assert payload["manifest_path"] is None
    assert not clean_ingest_env.ingest_root().exists()

    with get_connection("ingest_docs", settings=clean_ingest_env) as conn:
        run_cnt = conn.execute("SELECT COUNT(*) FROM ingest_docs.ingest_runs").fetchone()
        assert run_cnt == (0,)

    with respx.mock:
        respx.get("https://data.sec.gov/submissions/CIK0000000001.json").mock(
            return_value=httpx.Response(403)
        )
        fail_code = main(["run", "--source", "edgar", "--ciks", "1"])
        assert fail_code == 1


def test_integration_seed_42_count_5_rerun_manifests_and_pipeline_runs(
    clean_ingest_env: IngestDocsSettings,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_ua = clean_ingest_env.sec_user_agent.get_secret_value()

    exit_1 = main(["run", "--source", "synthetic", "--seed", "42", "--synthetic-count", "5"])
    assert exit_1 == 0
    summary_1 = json.loads(capsys.readouterr().out)
    assert summary_1["status"] == "completed"
    assert summary_1["docs_attempted"] == 5
    assert summary_1["docs_ingested"] == 5
    assert summary_1["docs_skipped_duplicate"] == 0
    assert summary_1["docs_failed"] == 0

    exit_2 = main(["run", "--source", "synthetic", "--seed", "42", "--synthetic-count", "5"])
    assert exit_2 == 0
    summary_2 = json.loads(capsys.readouterr().out)
    assert summary_2["status"] == "completed"
    assert summary_2["docs_attempted"] == 5
    assert summary_2["docs_ingested"] == 0
    assert summary_2["docs_skipped_duplicate"] == 5
    assert summary_2["docs_failed"] == 0

    manifests_dir = clean_ingest_env.ingest_root() / "manifests"
    assert list(manifests_dir.glob("*.tmp")) == []
    m1_path = Path(summary_1["manifest_path"])
    m2_path = Path(summary_2["manifest_path"])
    latest_path = Path(summary_2["latest_manifest_path"])
    assert m1_path.exists()
    assert m2_path.exists()
    assert latest_path.exists()

    m1 = IngestManifest.model_validate_json(m1_path.read_text(encoding="utf-8"))
    m2 = IngestManifest.model_validate_json(m2_path.read_text(encoding="utf-8"))
    latest = IngestManifest.model_validate_json(latest_path.read_text(encoding="utf-8"))
    assert str(m1.run_id) == summary_1["run_id"]
    assert str(m2.run_id) == summary_2["run_id"]
    assert latest.run_id == m2.run_id
    assert [d.doc_id for d in m1.documents] == [d.doc_id for d in m2.documents]
    assert secret_ua not in m1_path.read_text(encoding="utf-8")
    assert secret_ua not in latest_path.read_text(encoding="utf-8")

    with get_connection("ingest_docs", settings=clean_ingest_env) as conn:
        doc_count = conn.execute("SELECT COUNT(*) FROM ingest_docs.documents").fetchone()
        assert doc_count == (5,)

        r1_outcomes = conn.execute(
            "SELECT outcome FROM ingest_docs.run_documents WHERE run_id = %s",
            (m1.run_id,),
        ).fetchall()
        assert [row[0] for row in r1_outcomes] == ["inserted"] * 5

        r2_outcomes = conn.execute(
            "SELECT outcome FROM ingest_docs.run_documents WHERE run_id = %s",
            (m2.run_id,),
        ).fetchall()
        assert [row[0] for row in r2_outcomes] == ["deduplicated"] * 5

        for run_uuid in (m1.run_id, m2.run_id):
            ledger_row = conn.execute(
                "SELECT service_name, status, finished_at, metrics_json "
                "FROM platform.pipeline_runs WHERE run_id = %s",
                (run_uuid,),
            ).fetchone()
            assert ledger_row is not None
            service_name, status, finished_at, metrics_json = ledger_row
            assert service_name == "ingest_docs"
            assert status == "completed"
            assert finished_at is not None
            for metric_key in (
                "docs_attempted",
                "docs_ingested",
                "docs_skipped_duplicate",
                "docs_failed",
                "edgar_requests_total",
                "avg_req_per_sec",
                "run_duration_ms",
                "neon_storage_mb",
            ):
                assert metric_key in metrics_json


def test_integration_partial_run_1_corrupt_2_valid_and_ledger(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    valid_1 = generate_synthetic_invoice(42, 0)
    valid_2 = generate_synthetic_invoice(42, 1)
    corrupt_pdf = SourceItem(
        doc_type="sec_filing",
        mime_type="application/pdf",
        raw_bytes=b"NOT_A_PDF",
        source_uri="https://www.sec.gov/Archives/edgar/data/1/corrupt.pdf",
        filename="corrupt.pdf",
        relative_dir="edgar/0000000001/0000000001-26-000001",
    )

    result = run_ingest(
        "synthetic",
        seed=42,
        synthetic_count=0,
        settings=clean_ingest_env,
        extra_items=(valid_1, corrupt_pdf, valid_2),
    )
    assert result.status == "partial"
    assert result.docs_attempted == 3
    assert result.docs_ingested == 2
    assert result.docs_failed == 1

    q_files = list((clean_ingest_env.ingest_root() / "quarantine" / str(result.run_id)).iterdir())
    assert [p.name for p in q_files] == ["corrupt.pdf.err.json"]

    with get_connection("ingest_docs", settings=clean_ingest_env) as conn:
        run_row = conn.execute(
            "SELECT status, docs_attempted, docs_ingested, docs_failed, error_summary "
            "FROM ingest_docs.ingest_runs WHERE run_id = %s",
            (result.run_id,),
        ).fetchone()
        assert run_row is not None
        assert run_row[:4] == ("partial", 3, 2, 1)
        assert run_row[4] is not None and len(run_row[4]["errors"]) == 1

        doc_cnt = conn.execute("SELECT COUNT(*) FROM ingest_docs.documents").fetchone()
        assert doc_cnt == (2,)

        ledger = conn.execute(
            "SELECT status FROM platform.pipeline_runs WHERE run_id = %s",
            (result.run_id,),
        ).fetchone()
        assert ledger == ("partial",)


def test_adversarial_quarantine_zero_byte_corrupt_header_and_bad_utf8(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    valid_doc = generate_synthetic_invoice(77, 0)
    zero_pdf = SourceItem(
        doc_type="sec_filing",
        mime_type="application/pdf",
        raw_bytes=b"",
        source_uri="https://www.sec.gov/Archives/edgar/data/1/zero.pdf",
        filename="zero.pdf",
        relative_dir="edgar/0000000001/0000000001-26-000010",
    )
    bad_header_pdf = SourceItem(
        doc_type="sec_filing",
        mime_type="application/pdf",
        raw_bytes=b"<html>not a pdf</html>",
        source_uri="https://www.sec.gov/Archives/edgar/data/1/badhdr.pdf",
        filename="badhdr.pdf",
        relative_dir="edgar/0000000001/0000000001-26-000010",
    )
    zero_html = SourceItem(
        doc_type="sec_filing",
        mime_type="text/html",
        raw_bytes=b"",
        source_uri="https://www.sec.gov/Archives/edgar/data/1/zero.htm",
        filename="zero.htm",
        relative_dir="edgar/0000000001/0000000001-26-000010",
    )
    bad_utf8_html = SourceItem(
        doc_type="sec_filing",
        mime_type="text/html",
        raw_bytes=b"\x80\xff\xfe",
        source_uri="https://www.sec.gov/Archives/edgar/data/1/badutf8.htm",
        filename="badutf8.htm",
        relative_dir="edgar/0000000001/0000000001-26-000010",
    )

    result = run_ingest(
        "synthetic",
        seed=77,
        synthetic_count=0,
        settings=clean_ingest_env,
        extra_items=(zero_pdf, bad_header_pdf, zero_html, bad_utf8_html, valid_doc),
    )

    assert result.status == "partial"
    assert result.docs_attempted == 5
    assert result.docs_ingested == 1
    assert result.docs_failed == 4

    q_dir = clean_ingest_env.ingest_root() / "quarantine" / str(result.run_id)
    err_names = sorted(p.name for p in q_dir.glob("*.err.json"))
    assert err_names == [
        "badhdr.pdf.err.json",
        "badutf8.htm.err.json",
        "zero.htm.err.json",
        "zero.pdf.err.json",
    ]


@respx.mock
def test_integration_edgar_partial_unique_index_deduplicates_across_runs(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    sub_url = "https://data.sec.gov/submissions/CIK0000320193.json"
    doc_url = "https://www.sec.gov/Archives/edgar/data/320193/000032019326000001/filing.htm"
    v1_bytes = b"<html><body>Filing v1</body></html>"
    v2_bytes = generate_synthetic_invoice(42, 0).raw_bytes
    v1_id = compute_sha256(v1_bytes)
    v2_id = compute_sha256(v2_bytes)

    respx.get(sub_url).mock(
        return_value=httpx.Response(
            200,
            json={
                "filings": {
                    "recent": {
                        "accessionNumber": ["0000320193-26-000001"],
                        "form": ["10-K"],
                        "filingDate": ["2026-02-01"],
                        "primaryDocument": ["filing.htm"],
                    }
                }
            },
        )
    )
    respx.get(doc_url).mock(
        side_effect=[
            httpx.Response(200, content=v1_bytes, headers={"Content-Type": "text/html"}),
            httpx.Response(200, content=v2_bytes, headers={"Content-Type": "application/pdf"}),
        ]
    )

    r1 = run_ingest("edgar", ciks=("320193",), settings=clean_ingest_env)
    r2 = run_ingest("edgar", ciks=("320193",), settings=clean_ingest_env)

    assert r1.status == "completed"
    assert r1.docs_ingested == 1
    assert r2.status == "completed"
    assert r2.docs_ingested == 0
    assert r2.docs_skipped_duplicate == 1

    assert len(r2.manifest.documents) == 1
    doc2 = r2.manifest.documents[0]
    assert doc2.doc_id == v1_id
    assert doc2.mime_type == "text/html"
    assert doc2.file_path == f"edgar/0000320193/0000320193-26-000001/{v1_id}.html"
    assert doc2.byte_size == len(v1_bytes)
    assert doc2.page_count == 1
    assert doc2.locale_hint == "en_US"
    assert doc2.source_uri == doc_url

    ingest_root = clean_ingest_env.ingest_root()
    disk_file = ingest_root / doc2.file_path
    assert disk_file.exists()
    assert compute_sha256(disk_file.read_bytes()) == doc2.doc_id
    orphan_pdf = ingest_root / f"edgar/0000320193/0000320193-26-000001/{v2_id}.pdf"
    assert not orphan_pdf.exists()

    with get_connection("ingest_docs", settings=clean_ingest_env) as conn:
        doc_count = conn.execute("SELECT COUNT(*) FROM ingest_docs.documents").fetchone()
        assert doc_count == (1,)
        r2_outcome = conn.execute(
            "SELECT outcome FROM ingest_docs.run_documents WHERE run_id = %s",
            (r2.run_id,),
        ).fetchone()
        assert r2_outcome == ("deduplicated",)


@respx.mock
def test_edgar_manifest_carries_the_filing_record_on_first_run_and_dedup(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    sub_url = "https://data.sec.gov/submissions/CIK0000320193.json"
    doc_url = "https://www.sec.gov/Archives/edgar/data/320193/000032019326000001/filing.htm"
    respx.get(sub_url).mock(
        return_value=httpx.Response(
            200,
            json={
                "filings": {
                    "recent": {
                        "accessionNumber": ["0000320193-26-000001"],
                        "form": ["10-Q"],
                        "filingDate": ["2026-02-01"],
                        "primaryDocument": ["filing.htm"],
                    }
                }
            },
        )
    )
    respx.get(doc_url).mock(
        return_value=httpx.Response(
            200, content=b"<html><body>Filing</body></html>", headers={"Content-Type": "text/html"}
        )
    )
    first = run_ingest("edgar", ciks=("320193",), settings=clean_ingest_env)
    second = run_ingest("edgar", ciks=("320193",), settings=clean_ingest_env)
    assert second.docs_skipped_duplicate == 1
    for result in (first, second):
        (doc,) = result.manifest.documents
        assert doc.cik == "0000320193"
        assert doc.accession_number == "0000320193-26-000001"
        assert doc.form_type == "10-Q"
        assert str(doc.filing_date) == "2026-02-01"
    written = json.loads(
        (clean_ingest_env.ingest_root() / "manifests" / "latest.manifest.json").read_text()
    )
    assert written["documents"][0]["cik"] == "0000320193"
    assert written["documents"][0]["filing_date"] == "2026-02-01"


def test_manifest_takes_every_metadata_field_from_the_stored_row(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    html = b"<html><body>Same bytes under two filing records</body></html>"
    base = SourceItem(
        doc_type="sec_filing",
        mime_type="text/html",
        raw_bytes=html,
        source_uri="https://www.sec.gov/Archives/edgar/data/1/a.htm",
        filename="a.htm",
        relative_dir="edgar/0000000001/0000000001-26-000001",
        cik="0000000001",
        accession_number="0000000001-26-000001",
        form_type="10-K",
        filing_date=date(2026, 2, 1),
    )
    other = base.model_copy(
        update={
            "cik": "0000000002",
            "accession_number": "0000000002-26-000009",
            "form_type": "10-Q",
            "filing_date": date(2026, 5, 5),
        }
    )
    run_ingest(
        "synthetic", seed=1, synthetic_count=0, settings=clean_ingest_env, extra_items=(base,)
    )
    second = run_ingest(
        "synthetic", seed=1, synthetic_count=0, settings=clean_ingest_env, extra_items=(other,)
    )
    assert second.docs_skipped_duplicate == 1
    (doc,) = second.manifest.documents
    assert doc.cik == "0000000001"
    assert doc.accession_number == "0000000001-26-000001"
    assert doc.form_type == "10-K"
    assert doc.filing_date == date(2026, 2, 1)


def test_integration_unhandled_exception_finalizes_ingest_runs_failed(
    clean_ingest_env: IngestDocsSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_ua = clean_ingest_env.sec_user_agent.get_secret_value()

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError(f"boom with {secret_ua}")

    monkeypatch.setattr("ingest_docs.runner.store_and_persist_document", _boom)

    with pytest.raises(RuntimeError, match="boom"):
        run_ingest("synthetic", seed=42, synthetic_count=1, settings=clean_ingest_env)

    with get_connection("ingest_docs", settings=clean_ingest_env) as conn:
        ingest_row = conn.execute(
            "SELECT status, finished_at, error_summary FROM ingest_docs.ingest_runs "
            "ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        assert ingest_row is not None
        assert ingest_row[0] == "failed"
        assert ingest_row[1] is not None
        assert ingest_row[2] is not None
        assert secret_ua not in json.dumps(ingest_row[2])

        ledger_row = conn.execute(
            "SELECT status, error_summary FROM platform.pipeline_runs "
            "ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        assert ledger_row is not None
        assert ledger_row[0] == "failed"
        assert ledger_row[1] is not None and secret_ua not in ledger_row[1]


def test_failed_run_preserves_prior_latest_manifest(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    good = run_ingest("synthetic", seed=42, synthetic_count=2, settings=clean_ingest_env)
    assert good.status == "completed"
    assert good.latest_manifest_path is not None
    latest_path = Path(good.latest_manifest_path)
    prior_bytes = latest_path.read_bytes()

    corrupt_pdf = SourceItem(
        doc_type="sec_filing",
        mime_type="application/pdf",
        raw_bytes=b"NOT_A_PDF",
        source_uri="https://www.sec.gov/Archives/edgar/data/1/corrupt.pdf",
        filename="corrupt.pdf",
        relative_dir="edgar/0000000001/0000000001-26-000099",
    )
    failed = run_ingest(
        "synthetic",
        seed=42,
        synthetic_count=0,
        settings=clean_ingest_env,
        extra_items=(corrupt_pdf,),
    )
    assert failed.status == "failed"
    assert failed.manifest_path is not None and Path(failed.manifest_path).exists()
    assert failed.latest_manifest_path is None
    assert latest_path.read_bytes() == prior_bytes


def test_within_run_duplicate_doc_id_deduplicated_in_dry_and_live_runs(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    dup_item = generate_synthetic_invoice(42, 0)

    dry = run_ingest(
        "synthetic",
        seed=42,
        synthetic_count=0,
        dry_run=True,
        settings=clean_ingest_env,
        extra_items=(dup_item, dup_item),
    )
    assert dry.status == "completed"
    assert dry.docs_attempted == 2
    assert dry.docs_ingested == 1
    assert dry.docs_skipped_duplicate == 1
    assert len(dry.manifest.documents) == 1

    live = run_ingest(
        "synthetic",
        seed=42,
        synthetic_count=0,
        settings=clean_ingest_env,
        extra_items=(dup_item, dup_item),
    )
    assert live.status == "completed"
    assert live.docs_attempted == 2
    assert live.docs_ingested == 1
    assert live.docs_skipped_duplicate == 1
    assert len(live.manifest.documents) == 1

    with get_connection("ingest_docs", settings=clean_ingest_env) as conn:
        doc_cnt = conn.execute("SELECT COUNT(*) FROM ingest_docs.documents").fetchone()
        assert doc_cnt == (1,)
        run_doc_cnt = conn.execute(
            "SELECT outcome FROM ingest_docs.run_documents WHERE run_id = %s",
            (live.run_id,),
        ).fetchall()
        assert run_doc_cnt == [("inserted",)]


_REPO_WATCHLIST = (
    Path(__file__).resolve().parents[3] / "services/registry-sync/config/watchlist.yaml"
)


def test_dedup_rerun_restores_artifacts_missing_from_a_fresh_data_dir(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    r1 = run_ingest("synthetic", seed=42, synthetic_count=2, settings=clean_ingest_env)
    assert r1.docs_ingested == 2
    ingest_root = clean_ingest_env.ingest_root()
    shutil.rmtree(clean_ingest_env.data_dir)
    assert not ingest_root.exists()

    r2 = run_ingest("synthetic", seed=42, synthetic_count=2, settings=clean_ingest_env)
    assert r2.docs_ingested == 0
    assert r2.docs_skipped_duplicate == 2
    for doc in r2.manifest.documents:
        assert compute_sha256((ingest_root / doc.file_path).read_bytes()) == doc.doc_id
        assert doc.ground_truth_path is not None
        assert (ingest_root / doc.ground_truth_path).is_file()


def test_load_watchlist_ciks_reads_only_sec_entities(tmp_path: Path) -> None:
    path = tmp_path / "watchlist.yaml"
    path.write_text(
        "entities:\n"
        "  - {source: sec_edgar, external_id: '0000320193'}\n"
        "  - {source: companies_house, external_id: '00102498'}\n"
        "  - {source: sec_edgar, external_id: 789019}\n"
        "  - {source: sec_edgar, external_id: '0000320193'}\n",
        encoding="utf-8",
    )
    assert load_watchlist_ciks(path) == ("0000320193", "789019")
    assert len(load_watchlist_ciks(_REPO_WATCHLIST)) == 5

    bad = tmp_path / "bad.yaml"
    bad.write_text("- just a list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_watchlist_ciks(bad)


@respx.mock
def test_cli_watchlist_option_fetches_every_watchlist_cik(
    clean_ingest_env: IngestDocsSettings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    del clean_ingest_env
    path = tmp_path / "watchlist.yaml"
    path.write_text(
        "entities:\n"
        "  - {source: sec_edgar, external_id: '0000320193'}\n"
        "  - {source: sec_edgar, external_id: '0000789019'}\n"
        "  - {source: companies_house, external_id: '00102498'}\n",
        encoding="utf-8",
    )
    empty = {"filings": {"recent": {}}}
    first = respx.get("https://data.sec.gov/submissions/CIK0000320193.json").mock(
        return_value=httpx.Response(200, json=empty)
    )
    second = respx.get("https://data.sec.gov/submissions/CIK0000789019.json").mock(
        return_value=httpx.Response(200, json=empty)
    )
    extra = respx.get("https://data.sec.gov/submissions/CIK0001045810.json").mock(
        return_value=httpx.Response(200, json=empty)
    )

    exit_code = main(
        [
            "run",
            "--source",
            "edgar",
            "--ciks",
            "0001045810",
            "--watchlist",
            str(path),
        ]
    )

    assert exit_code in (0, 1)  # no filings in the mocked submissions
    assert first.call_count == 1
    assert second.call_count == 1
    assert extra.call_count == 1
    assert json.loads(capsys.readouterr().out)["edgar_requests_total"] == 3


def test_cli_watchlist_missing_file_is_a_usage_error(
    clean_ingest_env: IngestDocsSettings, tmp_path: Path
) -> None:
    del clean_ingest_env
    with pytest.raises(SystemExit) as excinfo:
        main(["run", "--source", "edgar", "--watchlist", str(tmp_path / "missing.yaml")])
    assert excinfo.value.code == 2


_ACCESSION = "0000000001-26-000007"
_FILING_DIR = f"edgar/0000000001/{_ACCESSION}"
_FILING_URI = "https://www.sec.gov/Archives/edgar/data/1/filing.htm"
_FILING_BODY = b"<html><body><p>Revenue</p><table><tr><td>Total</td><td>1,234</td></tr></table>"


def _filing_item(script_src: str) -> SourceItem:
    raw = _FILING_BODY + f'<script type="text/javascript"  src="{script_src}"></script>'.encode()
    return SourceItem(
        doc_type="sec_filing",
        mime_type="text/html",
        raw_bytes=raw + b"</body></html>",
        source_uri=_FILING_URI,
        filename="filing.htm",
        relative_dir=_FILING_DIR,
        cik="0000000001",
        accession_number=_ACCESSION,
        form_type="10-K",
        filing_date=date(2026, 1, 2),
    )


def _store(settings: IngestDocsSettings, item: SourceItem, run_id: object, root: Path):  # type: ignore[no-untyped-def]
    from ingest_docs.storage import store_and_persist_document

    return store_and_persist_document(
        settings,
        ingest_root=root,
        run_id=run_id,  # type: ignore[arg-type]
        item=item,
        doc_id=compute_sha256(item.raw_bytes),
        page_count=1,
    )


def _new_run(settings: IngestDocsSettings) -> object:
    from datetime import UTC, datetime

    from ingest_docs.storage import insert_ingest_run

    run_id = uuid4()
    insert_ingest_run(
        settings,
        run_id=run_id,
        doc_source="edgar",
        config_hash="x" * 8,
        seed=None,
        started_at=datetime.now(UTC),
    )
    return run_id


def test_dedup_restores_missing_file_when_only_bot_script_differs(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    from structlog.testing import capture_logs

    root = clean_ingest_env.ingest_root()
    first_item = _filing_item("/aaaa/bbbb")
    first = _store(clean_ingest_env, first_item, _new_run(clean_ingest_env), root)
    assert first.outcome == "inserted"
    stored_path = root / first.file_path
    stored_path.unlink()

    second_item = _filing_item("/Zz9_-/Qq/xyz")
    assert compute_sha256(second_item.raw_bytes) != first.doc_id
    with capture_logs() as logs:
        second = _store(clean_ingest_env, second_item, _new_run(clean_ingest_env), root)

    assert second.outcome == "deduplicated"
    assert second.doc_id == first.doc_id
    assert stored_path.read_bytes() == second_item.raw_bytes
    events = [e for e in logs if e["event"] == "ingest_restored_with_changed_bytes"]
    assert len(events) == 1
    assert events[0]["doc_id"] == first.doc_id
    assert events[0]["accession_number"] == _ACCESSION
    assert events[0]["byte_size_stored"] == first.byte_size
    assert events[0]["byte_size_fetched"] == len(second_item.raw_bytes)


def test_dedup_leaves_existing_file_untouched(clean_ingest_env: IngestDocsSettings) -> None:
    root = clean_ingest_env.ingest_root()
    first = _store(clean_ingest_env, _filing_item("/aaaa/bbbb"), _new_run(clean_ingest_env), root)
    stored_path = root / first.file_path
    original = stored_path.read_bytes()

    second = _store(clean_ingest_env, _filing_item("/other/path"), _new_run(clean_ingest_env), root)

    assert second.outcome == "deduplicated"
    assert stored_path.read_bytes() == original


def test_dedup_does_not_restore_when_content_really_changed(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    root = clean_ingest_env.ingest_root()
    first = _store(clean_ingest_env, _filing_item("/aaaa/bbbb"), _new_run(clean_ingest_env), root)
    stored_path = root / first.file_path
    stored_path.unlink()

    changed = _filing_item("/other/path")
    changed = changed.model_copy(
        update={"raw_bytes": changed.raw_bytes.replace(b"<p>Revenue</p>", b"<p>Revenue</p>" * 200)}
    )
    from structlog.testing import capture_logs

    with capture_logs() as logs:
        second = _store(clean_ingest_env, changed, _new_run(clean_ingest_env), root)

    assert second.outcome == "deduplicated"
    assert not stored_path.exists()
    assert [e["event"] for e in logs] == ["ingest_restore_skipped_mismatch"]


def test_restore_never_escapes_ingest_root(
    clean_ingest_env: IngestDocsSettings, tmp_path: Path
) -> None:
    root = clean_ingest_env.ingest_root()
    first = _store(clean_ingest_env, _filing_item("/aaaa/bbbb"), _new_run(clean_ingest_env), root)
    escaped = "../../escaped.html"
    with get_connection("ingest_docs", settings=clean_ingest_env) as conn:
        conn.execute(
            "UPDATE ingest_docs.documents SET file_path = %s WHERE doc_id = %s",
            (escaped, first.doc_id),
        )
        if not conn.autocommit:
            conn.commit()

    with pytest.raises(ValueError, match="escapes ingest_root"):
        _store(clean_ingest_env, _filing_item("/other/path"), _new_run(clean_ingest_env), root)
    assert not (root / escaped).resolve().exists()


def _file_sha256_of(settings: IngestDocsSettings, doc_id: str) -> str | None:
    with get_connection("ingest_docs", settings=settings) as conn:
        row = conn.execute(
            "SELECT file_sha256 FROM ingest_docs.documents WHERE doc_id = %s", (doc_id,)
        ).fetchone()
    assert row is not None
    return None if row[0] is None else str(row[0])


def test_restore_records_hash_of_the_bytes_written(clean_ingest_env: IngestDocsSettings) -> None:
    from structlog.testing import capture_logs

    root = clean_ingest_env.ingest_root()
    first = _store(clean_ingest_env, _filing_item("/aaaa/bbbb"), _new_run(clean_ingest_env), root)
    assert _file_sha256_of(clean_ingest_env, first.doc_id) is None
    stored_path = root / first.file_path
    stored_path.unlink()

    second_item = _filing_item("/Zz9_-/Qq/xyz")
    with capture_logs():
        _store(clean_ingest_env, second_item, _new_run(clean_ingest_env), root)

    assert _file_sha256_of(clean_ingest_env, first.doc_id) == compute_sha256(
        stored_path.read_bytes()
    )
    assert _file_sha256_of(clean_ingest_env, first.doc_id) == compute_sha256(second_item.raw_bytes)

    # A later run that finds the file present changes nothing.
    recorded = _file_sha256_of(clean_ingest_env, first.doc_id)
    _store(clean_ingest_env, _filing_item("/third/one"), _new_run(clean_ingest_env), root)
    assert _file_sha256_of(clean_ingest_env, first.doc_id) == recorded
    assert stored_path.read_bytes() == second_item.raw_bytes


def test_original_bytes_written_back_clear_the_recorded_hash(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    from structlog.testing import capture_logs

    root = clean_ingest_env.ingest_root()
    original = _filing_item("/aaaa/bbbb")
    first = _store(clean_ingest_env, original, _new_run(clean_ingest_env), root)
    stored_path = root / first.file_path
    stored_path.unlink()
    with capture_logs():
        _store(clean_ingest_env, _filing_item("/Zz9_-/Qq/xyz"), _new_run(clean_ingest_env), root)
    assert _file_sha256_of(clean_ingest_env, first.doc_id) is not None

    stored_path.unlink()
    _store(clean_ingest_env, original, _new_run(clean_ingest_env), root)

    assert stored_path.read_bytes() == original.raw_bytes
    assert _file_sha256_of(clean_ingest_env, first.doc_id) is None


def test_skipped_restore_leaves_hash_unset(clean_ingest_env: IngestDocsSettings) -> None:
    from structlog.testing import capture_logs

    root = clean_ingest_env.ingest_root()
    first = _store(clean_ingest_env, _filing_item("/aaaa/bbbb"), _new_run(clean_ingest_env), root)
    (root / first.file_path).unlink()
    changed = _filing_item("/other/path")
    changed = changed.model_copy(
        update={"raw_bytes": b"<html><body>different filing</body></html>"}
    )
    with capture_logs():
        _store(clean_ingest_env, changed, _new_run(clean_ingest_env), root)
    assert _file_sha256_of(clean_ingest_env, first.doc_id) is None
