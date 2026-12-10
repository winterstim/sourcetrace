from datetime import date
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import SecretStr

from ingest_docs.config import IngestDocsSettings, require_sec_user_agent
from ingest_docs.models import SourceRequest
from ingest_docs.runner import run_ingest
from ingest_docs.sources.edgar import (
    _infer_mime_type,
    _normalize_cik,
    _normalize_primary_doc_relpath,
    _parse_optional_date,
    _safe_doc_filename,
    fetch_edgar_batch,
)
from sourcetrace_platform.logging import configure_logging


def _sample_submissions(accession: str, form: str, primary_doc: str) -> dict[str, object]:
    return {
        "cik": "0000320193",
        "filings": {
            "recent": {
                "accessionNumber": [accession],
                "form": [form],
                "filingDate": ["2026-02-15"],
                "primaryDocument": [primary_doc],
            }
        },
    }


def _make_settings(
    tmp_path: Path,
    *,
    user_agent: str = "SourceTraceTest/1.0 role@example.test",
) -> IngestDocsSettings:
    return IngestDocsSettings(
        env="ci",
        database_url=SecretStr("postgres://postgres:postgres@localhost:5432/unused_test"),
        data_dir=tmp_path / "data",
        sec_user_agent=SecretStr(user_agent),
        edgar_max_rps=100.0,
    )


def test_require_sec_user_agent_rejects_blank(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, user_agent="   ")
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        require_sec_user_agent(settings)


@respx.mock
def test_edgar_fetch_200_html_and_pdf_with_user_agent(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, user_agent="SourceTraceClient/1.0 ops@example.test")
    logger = configure_logging("ingest_docs.test", settings)

    sub_url = "https://data.sec.gov/submissions/CIK0000320193.json"
    html_url = "https://www.sec.gov/Archives/edgar/data/320193/000032019326000001/filing.htm"
    pdf_url = "https://www.sec.gov/Archives/edgar/data/320193/000032019326000002/exhibit.pdf"

    respx.get(sub_url).mock(
        return_value=httpx.Response(
            200,
            json={
                "filings": {
                    "recent": {
                        "accessionNumber": ["0000320193-26-000001", "0000320193-26-000002"],
                        "form": ["10-K", "10-Q"],
                        "filingDate": ["2026-02-01", "2026-05-01"],
                        "primaryDocument": ["filing.htm", "exhibit.pdf"],
                    }
                }
            },
        )
    )
    respx.get(html_url).mock(
        return_value=httpx.Response(
            200,
            content=b"<html><body><h1>Form 10-K</h1></body></html>",
            headers={"Content-Type": "text/html"},
        )
    )
    respx.get(pdf_url).mock(
        return_value=httpx.Response(
            200,
            content=b"%PDF-1.4 fake pdf bytes",
            headers={"Content-Type": "application/pdf"},
        )
    )

    batch = fetch_edgar_batch(
        SourceRequest(ciks=("320193",), edgar_max_per_cik=2),
        settings,
        logger,
    )

    assert not batch.halted
    assert batch.requests_made == 3
    assert len(batch.items) == 2
    assert batch.items[0].mime_type == "text/html"
    assert batch.items[0].cik == "0000320193"
    assert batch.items[1].mime_type == "application/pdf"
    assert respx.calls[0].request.headers["User-Agent"] == "SourceTraceClient/1.0 ops@example.test"


@respx.mock
def test_edgar_retries_429_and_503(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    logger = configure_logging("ingest_docs.test", settings)

    sub_url = "https://data.sec.gov/submissions/CIK0000000001.json"
    doc_url = "https://www.sec.gov/Archives/edgar/data/1/000000000126000001/report.htm"

    respx.get(sub_url).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "0"}),
            httpx.Response(
                200,
                json=_sample_submissions("0000000001-26-000001", "10-K", "report.htm"),
            ),
        ]
    )
    respx.get(doc_url).mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(200, content=b"<html><body>Recovered</body></html>"),
        ]
    )

    batch = fetch_edgar_batch(SourceRequest(ciks=("1",)), settings, logger)
    assert not batch.halted
    assert len(batch.items) == 1
    assert batch.items[0].raw_bytes == b"<html><body>Recovered</body></html>"
    assert len(respx.calls) == 4


@respx.mock
def test_edgar_403_halts_immediately(clean_ingest_env: IngestDocsSettings) -> None:
    sub_url_1 = "https://data.sec.gov/submissions/CIK0000000001.json"
    doc_url_1 = "https://www.sec.gov/Archives/edgar/data/1/000000000126000001/first.htm"
    doc_url_2 = "https://www.sec.gov/Archives/edgar/data/1/000000000126000002/second.htm"
    sub_url_2 = "https://data.sec.gov/submissions/CIK0000000002.json"

    respx.get(sub_url_1).mock(
        return_value=httpx.Response(
            200,
            json={
                "filings": {
                    "recent": {
                        "accessionNumber": ["0000000001-26-000001", "0000000001-26-000002"],
                        "form": ["10-K", "10-K"],
                        "filingDate": ["2026-02-01", "2026-02-02"],
                        "primaryDocument": ["first.htm", "second.htm"],
                    }
                }
            },
        )
    )
    respx.get(doc_url_1).mock(
        return_value=httpx.Response(200, content=b"<html><body>OK</body></html>")
    )
    respx.get(doc_url_2).mock(return_value=httpx.Response(403))
    route_2 = respx.get(sub_url_2).mock(return_value=httpx.Response(200, json={}))

    result = run_ingest(
        "edgar",
        ciks=("0000000001", "0000000002"),
        settings=clean_ingest_env,
    )

    assert route_2.call_count == 0
    assert result.status == "partial"
    assert result.docs_ingested == 1


@respx.mock
def test_edgar_403_on_first_request_marks_failed(clean_ingest_env: IngestDocsSettings) -> None:
    respx.get("https://data.sec.gov/submissions/CIK0000000001.json").mock(
        return_value=httpx.Response(403)
    )
    route_2 = respx.get("https://data.sec.gov/submissions/CIK0000000002.json").mock(
        return_value=httpx.Response(200, json={})
    )

    result = run_ingest(
        "edgar",
        ciks=("0000000001", "0000000002"),
        settings=clean_ingest_env,
    )

    assert route_2.call_count == 0
    assert result.status == "failed"
    assert result.docs_ingested == 0


def test_require_sec_user_agent_rejects_empty_and_strips_valid(tmp_path: Path) -> None:
    empty_settings = _make_settings(tmp_path, user_agent="")
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        require_sec_user_agent(empty_settings)

    valid_settings = _make_settings(tmp_path, user_agent="  SourceTrace/1.0 ops@example.test  ")
    assert require_sec_user_agent(valid_settings) == "SourceTrace/1.0 ops@example.test"


def test_normalize_cik_pads_10_digits_and_rejects_invalid() -> None:
    assert _normalize_cik("320193") == ("0000320193", 320193)
    assert _normalize_cik(" 0000320193 ") == ("0000320193", 320193)
    assert _normalize_cik("1") == ("0000000001", 1)

    for bad_cik in ("", "   ", "abc", "320193-x", "12345678901"):
        with pytest.raises(ValueError, match="Invalid CIK"):
            _normalize_cik(bad_cik)


def test_edgar_helper_functions_mime_date_and_safe_filename() -> None:
    assert _infer_mime_type("exhibit.PDF", None) == "application/pdf"
    assert _infer_mime_type("exhibit.bin", "application/pdf; charset=binary") == "application/pdf"
    assert _infer_mime_type("filing.htm", "text/html") == "text/html"

    assert _parse_optional_date("2026-02-15") == date(2026, 2, 15)
    assert _parse_optional_date("") is None
    assert _parse_optional_date("not-a-date") is None
    assert _parse_optional_date(None) is None

    assert _safe_doc_filename("/ix?doc=/Archives/filing.htm") == "filing.htm"
    assert _normalize_primary_doc_relpath("/ix?doc=/Archives/filing.htm") == (
        "filing.htm",
        "filing.htm",
    )
    assert _normalize_primary_doc_relpath("dir/report.pdf") == ("dir/report.pdf", "report.pdf")
    assert _safe_doc_filename("dir/report.pdf") == "report.pdf"
    assert _safe_doc_filename("../secret.htm") is None
    assert _safe_doc_filename("a/../b.htm") is None
    assert _safe_doc_filename(".") is None
    assert _safe_doc_filename("..") is None
    assert _safe_doc_filename("bad\\name.htm") is None
    assert _safe_doc_filename("bad\x00.htm") is None
    assert _safe_doc_filename("bad\n.htm") is None
    assert _safe_doc_filename("   ") is None
    long_name = _safe_doc_filename("a" * 240 + ".htm")
    assert long_name is not None and long_name.endswith(".htm") and len(long_name) <= 180


def test_edgar_empty_ciks_returns_empty_batch_without_requiring_user_agent(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, user_agent="")
    logger = configure_logging("ingest_docs.test", settings)
    batch = fetch_edgar_batch(SourceRequest(ciks=()), settings, logger)
    assert batch.items == []
    assert batch.requests_made == 0
    assert batch.halted is False


@respx.mock
def test_edgar_403_on_second_cik_submissions_halts_third_and_marks_partial(
    clean_ingest_env: IngestDocsSettings,
) -> None:
    respx.get("https://data.sec.gov/submissions/CIK0000000001.json").mock(
        return_value=httpx.Response(
            200,
            json=_sample_submissions("0000000001-26-000001", "10-K", "first.htm"),
        )
    )
    respx.get("https://www.sec.gov/Archives/edgar/data/1/000000000126000001/first.htm").mock(
        return_value=httpx.Response(200, content=b"<html><body>Entity 1</body></html>")
    )
    respx.get("https://data.sec.gov/submissions/CIK0000000002.json").mock(
        return_value=httpx.Response(403)
    )
    route_3 = respx.get("https://data.sec.gov/submissions/CIK0000000003.json").mock(
        return_value=httpx.Response(200, json={})
    )

    result = run_ingest(
        "edgar",
        ciks=("1", "2", "3"),
        settings=clean_ingest_env,
    )

    assert route_3.call_count == 0
    assert result.status == "partial"
    assert result.docs_ingested == 1


@respx.mock
def test_edgar_adversarial_404_invalid_json_traversal_and_timeout_resilience(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    logger = configure_logging("ingest_docs.test", settings)

    # CIK 1: invalid JSON submissions
    respx.get("https://data.sec.gov/submissions/CIK0000000001.json").mock(
        return_value=httpx.Response(200, content=b"{not-json")
    )
    # CIK 2: transport error on submissions
    respx.get("https://data.sec.gov/submissions/CIK0000000002.json").mock(
        side_effect=httpx.ConnectTimeout("timed out")
    )
    # CIK 3: traversal primaryDocument skipped, 404 doc skipped, valid doc succeeds
    respx.get("https://data.sec.gov/submissions/CIK0000000003.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "filings": {
                    "recent": {
                        "accessionNumber": [
                            "0000000003-26-000001",
                            "0000000003-26-000002",
                            "0000000003-26-000003",
                        ],
                        "form": ["10-K", "10-K", "10-K"],
                        "filingDate": ["2026-03-01", "2026-03-02", "2026-03-03"],
                        "primaryDocument": ["../escape.htm", "missing.htm", "valid.htm"],
                    }
                }
            },
        )
    )
    respx.get("https://www.sec.gov/Archives/edgar/data/3/000000000326000002/missing.htm").mock(
        return_value=httpx.Response(404)
    )
    respx.get("https://www.sec.gov/Archives/edgar/data/3/000000000326000003/valid.htm").mock(
        return_value=httpx.Response(200, content=b"<html><body>Valid 10-K</body></html>")
    )

    batch = fetch_edgar_batch(
        SourceRequest(ciks=("1", "2", "3"), edgar_max_per_cik=3),
        settings,
        logger,
    )

    assert not batch.halted
    assert len(batch.items) == 1
    assert batch.items[0].filename == "valid.htm"
    assert len(batch.errors) >= 3


@respx.mock
def test_edgar_malformed_submissions_invalid_accession_and_oversized_content(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    logger = configure_logging("ingest_docs.test", settings)

    respx.get("https://data.sec.gov/submissions/CIK0000000001.json").mock(
        return_value=httpx.Response(200, json={"filings": None})
    )
    respx.get("https://data.sec.gov/submissions/CIK0000000002.json").mock(
        return_value=httpx.Response(200, json=["unexpected-list"])
    )
    respx.get("https://data.sec.gov/submissions/CIK0000000003.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "filings": {
                    "recent": {
                        "accessionNumber": ["../bad-accession", "0000000003-26-000001"],
                        "form": ["10-K", "10-K"],
                        "filingDate": ["2026-03-01", "2026-03-02"],
                        "primaryDocument": ["ignored.htm", "huge.htm"],
                    }
                }
            },
        )
    )
    respx.get("https://www.sec.gov/Archives/edgar/data/3/000000000326000001/huge.htm").mock(
        return_value=httpx.Response(
            200,
            content=b"<html>ok</html>",
            headers={"Content-Type": "text/html", "Content-Length": str(30 * 1024 * 1024)},
        )
    )

    batch = fetch_edgar_batch(
        SourceRequest(ciks=("1", "2", "3"), edgar_max_per_cik=2),
        settings,
        logger,
    )
    assert not batch.halted
    assert batch.items == []
    assert len(batch.errors) == 4


@respx.mock
def test_edgar_skips_null_entries_in_recent_filings_without_fetching_none(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    logger = configure_logging("ingest_docs.test", settings)

    respx.get("https://data.sec.gov/submissions/CIK0000000001.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "filings": {
                    "recent": {
                        "accessionNumber": [
                            "0000000001-26-000001",
                            None,
                            "0000000001-26-000003",
                        ],
                        "form": ["10-K", "10-K", None],
                        "filingDate": ["2026-03-01", "2026-03-02", "2026-03-03"],
                        "primaryDocument": [None, "valid.htm", None],
                    }
                }
            },
        )
    )
    none_route = respx.get(
        "https://www.sec.gov/Archives/edgar/data/1/000000000126000001/None"
    ).mock(return_value=httpx.Response(404))

    batch = fetch_edgar_batch(SourceRequest(ciks=("1",), edgar_max_per_cik=3), settings, logger)
    assert none_route.call_count == 0
    assert batch.items == []
    assert len(batch.errors) == 2
