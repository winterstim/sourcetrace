import hashlib
import json
from pathlib import Path
from uuid import uuid4

import httpx
import psycopg
import pytest
import respx
from pydantic import ValidationError

from core_verify import parse_document
from ingest_docs import (
    DocumentTruth,
    ExpectedFieldTruth,
    IngestManifest,
    ManifestDocument,
    SourceItem,
    get_source_fetcher,
    list_sources,
    run_ingest,
)
from ingest_docs.config import IngestDocsSettings
from ingest_docs.models import DegradationProfile, validate_bbox_norm, validate_doc_id
from sourcetrace_platform.db import get_connection

_REPO_ROOT = Path(__file__).resolve().parents[3]
_GOLDEN_DIR = _REPO_ROOT / "fixtures" / "golden_bench"


def test_validate_doc_id_and_bbox_norm() -> None:
    valid_id = "a" * 64
    assert validate_doc_id(valid_id) == valid_id

    with pytest.raises(ValueError, match="64-character"):
        validate_doc_id("abc123")
    with pytest.raises(ValueError, match="64-character"):
        validate_doc_id("A" * 64)

    assert validate_bbox_norm((0.1, 0.2, 0.5, 0.6)) == (0.1, 0.2, 0.5, 0.6)
    with pytest.raises(ValueError, match="bbox_norm"):
        validate_bbox_norm((0.5, 0.2, 0.5, 0.6))
    with pytest.raises(ValueError, match="bbox_norm"):
        validate_bbox_norm((-0.1, 0.2, 0.5, 0.6))
    with pytest.raises(ValueError, match="bbox_norm"):
        validate_bbox_norm((0.1, 0.2, 1.1, 0.6))


def test_pydantic_models_validate_and_reject_invalid() -> None:
    doc_id = "b" * 64
    degradation = DegradationProfile(dpi=150, rotation_deg=90, noise_sigma=3.5)
    field = ExpectedFieldTruth(
        value=1234.50,
        value_type="currency",
        currency="EUR",
        page_num=1,
        bbox_norm=(0.1, 0.2, 0.3, 0.25),
    )
    truth = DocumentTruth(
        doc_id=doc_id,
        seed=42,
        template_id="classic_services",
        locale_hint="en_GB",
        currency="EUR",
        date_format="DD/MM/YYYY",
        degradation=degradation,
        expected_fields={"total_amount": field},
    )
    assert truth.expected_fields["total_amount"].value == 1234.50

    manifest_doc = ManifestDocument(
        doc_id=doc_id,
        doc_type="synthetic_invoice",
        mime_type="application/pdf",
        file_path=f"synthetic/42/{doc_id}.pdf",
        byte_size=1024,
        page_count=1,
        locale_hint="en_GB",
        ground_truth_path=f"synthetic/42/{doc_id}.truth.json",
    )
    manifest = IngestManifest(
        run_id=uuid4(),
        doc_source="synthetic_invoice",
        status="completed",
        seed=42,
        generated_at="2026-12-09T18:00:00Z",  # type: ignore[arg-type]
        documents=[manifest_doc],
    )
    assert len(manifest.documents) == 1

    with pytest.raises(ValidationError):
        ManifestDocument(
            doc_id="bad",
            doc_type="synthetic_invoice",
            mime_type="application/pdf",
            file_path="bad.pdf",
            byte_size=100,
            page_count=1,
        )

    with pytest.raises(ValidationError):
        ManifestDocument(
            doc_id=doc_id,
            doc_type="synthetic_invoice",
            mime_type="application/pdf",
            file_path="zero.pdf",
            byte_size=0,
            page_count=1,
        )

    with pytest.raises(ValidationError):
        DegradationProfile(dpi=150, rotation_deg=45, noise_sigma=1.0)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ExpectedFieldTruth(
            value="x",
            value_type="string",
            page_num=0,
            bbox_norm=(0.1, 0.2, 0.3, 0.4),
        )

    with pytest.raises(ValidationError):
        IngestManifest(
            run_id=uuid4(),
            doc_source="invalid",  # type: ignore[arg-type]
            status="completed",
            generated_at="2026-12-09T18:00:00Z",  # type: ignore[arg-type]
            documents=[],
        )

    for bad_rel_dir in ("/abs/path", "edgar/../escape", "edgar\\win", "edgar/\x00bad", "."):
        with pytest.raises(ValidationError):
            SourceItem(
                doc_type="sec_filing",
                mime_type="text/html",
                raw_bytes=b"<html></html>",
                source_uri="https://www.sec.gov/1.htm",
                filename="1.htm",
                relative_dir=bad_rel_dir,
            )


def test_source_registry_and_alias() -> None:
    assert list_sources() == ("edgar", "synthetic_invoice")
    edgar_fetcher = get_source_fetcher("edgar")
    syn_fetcher = get_source_fetcher("synthetic_invoice")
    assert callable(edgar_fetcher)
    assert callable(syn_fetcher)
    assert edgar_fetcher is not syn_fetcher
    assert get_source_fetcher("synthetic") is syn_fetcher
    with pytest.raises(ValueError, match="Unknown source"):
        get_source_fetcher("nonexistent_source")


def test_golden_bench_fixtures_contract_and_size(tmp_path: Path) -> None:
    manifest_path = _GOLDEN_DIR / "manifest.json"
    assert manifest_path.exists()

    total_bytes = sum(p.stat().st_size for p in _GOLDEN_DIR.rglob("*") if p.is_file())
    assert total_bytes < 5 * 1024 * 1024

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["golden_set_id"] == "v1.0"
    parsed_manifest = IngestManifest.model_validate(manifest)
    docs = manifest["documents"]
    assert len(docs) == 10
    assert len(parsed_manifest.documents) == 10

    synthetic_count = sum(1 for d in docs if d["doc_type"] == "synthetic_invoice")
    edgar_count = sum(1 for d in docs if d["doc_type"] == "sec_filing")
    assert synthetic_count == 8
    assert edgar_count == 2

    cache_dir = tmp_path / "cache"
    for entry in docs:
        doc_path = _REPO_ROOT / entry["file_path"]
        truth_path = _REPO_ROOT / entry["ground_truth_path"]
        assert doc_path.exists()
        assert truth_path.exists()

        raw_bytes = doc_path.read_bytes()
        assert hashlib.sha256(raw_bytes).hexdigest() == entry["doc_id"]
        assert len(raw_bytes) == entry["byte_size"]

        truth = DocumentTruth.model_validate_json(truth_path.read_text(encoding="utf-8"))
        assert truth.doc_id == entry["doc_id"]

        for field_name, exp in entry["expected_fields"].items():
            assert "expected_page" not in exp
            validated_exp = ExpectedFieldTruth.model_validate(exp)
            assert validated_exp.page_num == truth.expected_fields[field_name].page_num
            assert validated_exp.bbox_norm == truth.expected_fields[field_name].bbox_norm

        parsed = parse_document(doc_path, entry["doc_id"], cache_dir=cache_dir)
        assert parsed.page_count == entry["page_count"]


def test_contract_golden_manifest_and_truth_schemas() -> None:
    manifest = json.loads((_GOLDEN_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert {"golden_set_id", "documents"}.issubset(manifest.keys())
    assert isinstance(manifest["golden_set_id"], str) and manifest["golden_set_id"]
    assert isinstance(manifest["documents"], list) and len(manifest["documents"]) >= 10
    IngestManifest.model_validate(manifest)

    for doc_entry in manifest["documents"]:
        for key in ("doc_id", "doc_type", "file_path", "locale_hint", "expected_fields"):
            assert key in doc_entry, f"Missing {key!r} in golden manifest entry"
        assert doc_entry["doc_type"] in ("sec_filing", "synthetic_invoice")
        assert isinstance(doc_entry["expected_fields"], dict) and doc_entry["expected_fields"]
        for field_name, exp in doc_entry["expected_fields"].items():
            assert "value" in exp, f"Missing value for {field_name}"
            assert exp["value_type"] in ("number", "currency", "date", "string")
            assert "currency" in exp
            assert isinstance(exp["page_num"], int) and exp["page_num"] >= 1
            assert "expected_page" not in exp

        truth_raw = json.loads(
            (_REPO_ROOT / doc_entry["ground_truth_path"]).read_text(encoding="utf-8")
        )
        for key in (
            "doc_id",
            "seed",
            "template_id",
            "locale_hint",
            "currency",
            "date_format",
            "degradation",
            "expected_fields",
        ):
            assert key in truth_raw, f"Missing {key!r} in .truth.json"
        assert set(truth_raw["degradation"].keys()) == {"dpi", "rotation_deg", "noise_sigma"}


def test_contract_ingest_docs_postgres_tables_and_constraints(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    with get_connection("ingest_docs", settings=clean_ingest_env) as conn:
        runs_cols = conn.execute(
            """
            SELECT column_name, data_type, is_nullable
            FROM information_schema.columns
            WHERE table_schema = 'ingest_docs' AND table_name = 'ingest_runs'
            ORDER BY ordinal_position
            """
        ).fetchall()
        assert runs_cols == [
            ("run_id", "uuid", "NO"),
            ("doc_source", "text", "NO"),
            ("config_hash", "text", "NO"),
            ("seed", "integer", "YES"),
            ("status", "text", "NO"),
            ("started_at", "timestamp with time zone", "NO"),
            ("finished_at", "timestamp with time zone", "YES"),
            ("docs_attempted", "integer", "NO"),
            ("docs_ingested", "integer", "NO"),
            ("docs_skipped_duplicate", "integer", "NO"),
            ("docs_failed", "integer", "NO"),
            ("error_summary", "jsonb", "YES"),
        ]

        docs_cols = conn.execute(
            """
            SELECT column_name, data_type, character_maximum_length, is_nullable
            FROM information_schema.columns
            WHERE table_schema = 'ingest_docs' AND table_name = 'documents'
            ORDER BY ordinal_position
            """
        ).fetchall()
        assert docs_cols == [
            ("doc_id", "character", 64, "NO"),
            ("doc_type", "text", None, "NO"),
            ("mime_type", "text", None, "NO"),
            ("file_path", "text", None, "NO"),
            ("byte_size", "bigint", None, "NO"),
            ("page_count", "integer", None, "YES"),
            ("source_uri", "text", None, "NO"),
            ("locale_hint", "text", None, "NO"),
            ("cik", "text", None, "YES"),
            ("accession_number", "text", None, "YES"),
            ("form_type", "text", None, "YES"),
            ("filing_date", "date", None, "YES"),
            ("template_id", "text", None, "YES"),
            ("synthetic_seed", "integer", None, "YES"),
            ("degradation_profile", "jsonb", None, "YES"),
            ("ground_truth_path", "text", None, "YES"),
            ("first_seen_run_id", "uuid", None, "NO"),
            ("created_at", "timestamp with time zone", None, "NO"),
            ("file_sha256", "text", None, "YES"),
        ]

        run_docs_cols = conn.execute(
            """
            SELECT column_name, data_type, character_maximum_length, is_nullable
            FROM information_schema.columns
            WHERE table_schema = 'ingest_docs' AND table_name = 'run_documents'
            ORDER BY ordinal_position
            """
        ).fetchall()
        assert run_docs_cols == [
            ("run_id", "uuid", None, "NO"),
            ("doc_id", "character", 64, "NO"),
            ("outcome", "text", None, "NO"),
        ]

        idx_def = conn.execute(
            """
            SELECT indexdef
            FROM pg_indexes
            WHERE schemaname = 'ingest_docs'
              AND tablename = 'documents'
              AND indexname = 'idx_ingest_docs_documents_edgar_unique'
            """
        ).fetchone()
        assert idx_def is not None
        assert "UNIQUE INDEX" in idx_def[0]
        assert "doc_type, accession_number, source_uri" in idx_def[0]
        assert "accession_number IS NOT NULL" in idx_def[0]

        run_id = uuid4()
        conn.execute(
            "INSERT INTO ingest_docs.ingest_runs (run_id, doc_source, config_hash, status) "
            "VALUES (%s, 'all', 'cfg', 'running')",
            (run_id,),
        )
        conn.commit()

        # Check constraints on ingest_runs
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(
                "INSERT INTO ingest_docs.ingest_runs (run_id, doc_source, config_hash, status) "
                "VALUES (%s, 'invalid_source', 'cfg', 'running')",
                (uuid4(),),
            )
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(
                "INSERT INTO ingest_docs.ingest_runs (run_id, doc_source, config_hash, status) "
                "VALUES (%s, 'all', 'cfg', 'unknown_status')",
                (uuid4(),),
            )

        # Check constraints on documents
        doc_a = "a" * 64
        doc_b = "b" * 64
        insert_doc_sql = (
            "INSERT INTO ingest_docs.documents "
            "(doc_id, doc_type, mime_type, file_path, byte_size, source_uri, "
            "accession_number, first_seen_run_id) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"
        )
        bad_doc_cases = [
            (doc_a, "bad_type", "application/pdf", "x.pdf", 10, "u", None, run_id),
            (doc_a, "sec_filing", "text/plain", "x.txt", 10, "u", None, run_id),
            (doc_a, "sec_filing", "application/pdf", "x.pdf", 0, "u", None, run_id),
        ]
        for params in bad_doc_cases:
            with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
                conn.execute(insert_doc_sql, params)

        # Partial unique index allows NULL accession_number duplicates on source_uri
        conn.execute(
            insert_doc_sql,
            (
                doc_a,
                "synthetic_invoice",
                "application/pdf",
                "a.pdf",
                10,
                "syn://same",
                None,
                run_id,
            ),
        )
        conn.execute(
            insert_doc_sql,
            (
                doc_b,
                "synthetic_invoice",
                "application/pdf",
                "b.pdf",
                10,
                "syn://same",
                None,
                run_id,
            ),
        )
        conn.commit()

        # Partial unique index rejects duplicate (doc_type, accession_number, source_uri)
        doc_c = "c" * 64
        doc_d = "d" * 64
        conn.execute(
            insert_doc_sql,
            (
                doc_c,
                "sec_filing",
                "text/html",
                "c.html",
                10,
                "https://sec.gov/1",
                "0001-26-0001",
                run_id,
            ),
        )
        conn.commit()
        with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
            conn.execute(
                insert_doc_sql,
                (
                    doc_d,
                    "sec_filing",
                    "text/html",
                    "d.html",
                    12,
                    "https://sec.gov/1",
                    "0001-26-0001",
                    run_id,
                ),
            )

        # Check constraint on run_documents.outcome
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(
                "INSERT INTO ingest_docs.run_documents (run_id, doc_id, outcome) "
                "VALUES (%s, %s, 'bad_outcome')",
                (run_id, doc_a),
            )


@respx.mock
def test_contract_artifact_paths_for_edgar_and_synthetic(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    respx.get("https://data.sec.gov/submissions/CIK0000320193.json").mock(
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
    respx.get("https://www.sec.gov/Archives/edgar/data/320193/000032019326000001/filing.htm").mock(
        return_value=httpx.Response(200, content=b"<html><body>10-K</body></html>")
    )

    result = run_ingest(
        "all",
        seed=42,
        ciks=("320193",),
        synthetic_count=1,
        settings=clean_ingest_env,
    )
    assert result.status == "completed"
    assert len(result.manifest.documents) == 2

    edgar_doc = next(d for d in result.manifest.documents if d.doc_type == "sec_filing")
    syn_doc = next(d for d in result.manifest.documents if d.doc_type == "synthetic_invoice")

    assert edgar_doc.file_path == f"edgar/0000320193/0000320193-26-000001/{edgar_doc.doc_id}.html"
    assert edgar_doc.ground_truth_path is None
    assert syn_doc.file_path == f"synthetic/42/{syn_doc.doc_id}.pdf"
    assert syn_doc.ground_truth_path == f"synthetic/42/{syn_doc.doc_id}.truth.json"

    ingest_root = clean_ingest_env.ingest_root()
    assert result.manifest_path == str(ingest_root / "manifests" / f"{result.run_id}.manifest.json")
    assert result.latest_manifest_path == str(ingest_root / "manifests" / "latest.manifest.json")
