import re
from datetime import date
from pathlib import PurePosixPath

import httpx
import structlog

from ingest_docs.config import IngestDocsSettings, require_sec_user_agent
from ingest_docs.models import MimeType, SourceBatch, SourceItem, SourceRequest
from ingest_docs.storage import MAX_HTML_BYTES, MAX_PDF_BYTES
from sourcetrace_platform.http import RateLimitedClient

_SUBMISSIONS_URL_TMPL = "https://data.sec.gov/submissions/CIK{cik10}.json"
_ARCHIVE_URL_TMPL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{doc_name}"
_ACCESSION_RE = re.compile(r"\A\d{10}-\d{2}-\d{6}\Z")
_MAX_SUBMISSIONS_BYTES = MAX_PDF_BYTES
_MAX_FILENAME_LEN = 180


def _normalize_cik(raw_cik: str) -> tuple[str, int]:
    cleaned = raw_cik.strip()
    if not cleaned or not cleaned.isascii() or not cleaned.isdigit() or len(cleaned) > 10:
        raise ValueError(f"Invalid CIK {raw_cik!r}: expected 1 to 10 digits")
    return cleaned.zfill(10), int(cleaned)


def _infer_mime_type(doc_name: str, content_type: str | None) -> MimeType:
    lower_name = doc_name.lower()
    if lower_name.endswith(".pdf"):
        return "application/pdf"
    if content_type and "application/pdf" in content_type.lower():
        return "application/pdf"
    return "text/html"


def _parse_optional_date(raw: object) -> date | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return date.fromisoformat(raw.strip())
    except ValueError:
        return None


def _safe_doc_filename(primary_doc: str) -> str | None:
    if "\x00" in primary_doc or "\\" in primary_doc:
        return None
    if any(ord(ch) < 32 for ch in primary_doc):
        return None
    stripped = primary_doc.strip()
    if stripped.startswith("/ix?doc="):
        stripped = stripped.removeprefix("/ix?doc=")
    stripped = stripped.lstrip("/")
    if not stripped:
        return None
    posix = PurePosixPath(stripped)
    if any(part == ".." for part in posix.parts):
        return None
    name = posix.name
    if name in ("", ".", ".."):
        return None
    if len(name) > _MAX_FILENAME_LEN:
        suffix = posix.suffix[:16]
        stem = posix.stem[: _MAX_FILENAME_LEN - len(suffix)]
        name = f"{stem}{suffix}" if stem else name[:_MAX_FILENAME_LEN]
    return name


def _normalize_primary_doc_relpath(primary_doc: str) -> tuple[str, str] | None:
    safe_name = _safe_doc_filename(primary_doc)
    if safe_name is None:
        return None
    stripped = primary_doc.strip()
    if stripped.startswith("/ix?doc="):
        return safe_name, safe_name
    return stripped.lstrip("/"), safe_name


def _max_bytes_for_mime(mime_type: MimeType) -> int:
    return MAX_PDF_BYTES if mime_type == "application/pdf" else MAX_HTML_BYTES


def _exceeds_content_length(response: httpx.Response, max_bytes: int) -> bool:
    raw_len = response.headers.get("Content-Length")
    if raw_len is None:
        return False
    try:
        declared = int(raw_len.strip())
    except ValueError:
        return False
    return declared > max_bytes


def _fetch_with_403_check(
    client: RateLimitedClient,
    url: str,
    batch: SourceBatch,
    logger: structlog.typing.FilteringBoundLogger,
    *,
    context_label: str,
    cik10: str,
    accession_number: str | None = None,
) -> httpx.Response | None:
    batch.requests_made += 1
    try:
        return client.get(url)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 403:
            logger.warning(
                "edgar_forbidden_halt",
                cik=cik10,
                accession_number=accession_number,
                status_code=403,
            )
            batch.halted = True
            batch.halt_reason = "HTTP 403 Forbidden from SEC EDGAR"
            batch.errors.append(f"{context_label}: HTTP 403 Forbidden")
            return None
        logger.warning(
            "edgar_http_error",
            cik=cik10,
            accession_number=accession_number,
            status_code=exc.response.status_code,
        )
        batch.errors.append(f"{context_label}: HTTP {exc.response.status_code}")
        return None
    except httpx.HTTPError as exc:
        logger.warning(
            "edgar_transport_error",
            cik=cik10,
            accession_number=accession_number,
            error=type(exc).__name__,
        )
        batch.errors.append(f"{context_label}: {type(exc).__name__}")
        return None


def _extract_recent_rows(
    sub_json: object,
) -> tuple[list[object], list[object], list[object], list[object]] | None:
    if not isinstance(sub_json, dict):
        return None
    filings = sub_json.get("filings")
    if not isinstance(filings, dict):
        return None
    recent = filings.get("recent")
    if not isinstance(recent, dict):
        return None

    accessions = recent.get("accessionNumber")
    forms = recent.get("form")
    primary_docs = recent.get("primaryDocument")
    filing_dates = recent.get("filingDate", [])
    if (
        not isinstance(accessions, list)
        or not isinstance(forms, list)
        or not isinstance(primary_docs, list)
        or not isinstance(filing_dates, list)
    ):
        return None
    return accessions, forms, filing_dates, primary_docs


def _process_cik_submissions(
    client: RateLimitedClient,
    cik10: str,
    cik_int: int,
    request: SourceRequest,
    batch: SourceBatch,
    logger: structlog.typing.FilteringBoundLogger,
) -> None:
    submissions_url = _SUBMISSIONS_URL_TMPL.format(cik10=cik10)
    sub_resp = _fetch_with_403_check(
        client,
        submissions_url,
        batch,
        logger,
        context_label=f"CIK {cik10}",
        cik10=cik10,
    )
    if sub_resp is None:
        return
    if _exceeds_content_length(sub_resp, _MAX_SUBMISSIONS_BYTES) or (
        len(sub_resp.content) > _MAX_SUBMISSIONS_BYTES
    ):
        batch.errors.append(f"CIK {cik10}: submissions payload exceeds byte limit")
        return

    try:
        sub_json: object = sub_resp.json()
    except ValueError as exc:
        batch.errors.append(f"CIK {cik10}: invalid JSON submissions ({exc})")
        return

    recent_rows = _extract_recent_rows(sub_json)
    if recent_rows is None:
        batch.errors.append(f"CIK {cik10}: malformed filings.recent payload")
        return

    accessions, forms, filing_dates, primary_docs = recent_rows
    target_forms = frozenset(request.edgar_forms)
    fetched_for_cik = 0
    row_count = min(len(accessions), len(forms), len(primary_docs))

    for idx in range(row_count):
        if batch.halted or fetched_for_cik >= request.edgar_max_per_cik:
            break

        raw_form = forms[idx]
        if not isinstance(raw_form, str):
            continue
        form_type = raw_form.strip()
        if target_forms and form_type not in target_forms:
            continue

        raw_accession = accessions[idx]
        raw_doc = primary_docs[idx]
        if not isinstance(raw_accession, str) or not isinstance(raw_doc, str):
            batch.errors.append(f"CIK {cik10}: non-string accessionNumber or primaryDocument")
            continue

        accession_no = raw_accession.strip()
        if not _ACCESSION_RE.match(accession_no):
            batch.errors.append(f"CIK {cik10}: invalid accession number {accession_no!r}")
            continue

        normalized_doc = _normalize_primary_doc_relpath(raw_doc)
        if normalized_doc is None:
            batch.errors.append(f"{accession_no}: invalid primaryDocument path")
            continue
        doc_relpath, safe_name = normalized_doc

        acc_nodash = accession_no.replace("-", "")
        doc_url = _ARCHIVE_URL_TMPL.format(
            cik_int=cik_int,
            acc_nodash=acc_nodash,
            doc_name=doc_relpath,
        )
        doc_resp = _fetch_with_403_check(
            client,
            doc_url,
            batch,
            logger,
            context_label=f"{accession_no}/{safe_name}",
            cik10=cik10,
            accession_number=accession_no,
        )
        if doc_resp is None:
            continue

        mime_type = _infer_mime_type(safe_name, doc_resp.headers.get("Content-Type"))
        max_bytes = _max_bytes_for_mime(mime_type)
        if _exceeds_content_length(doc_resp, max_bytes) or len(doc_resp.content) > max_bytes:
            batch.errors.append(f"{accession_no}/{safe_name}: document exceeds {max_bytes} bytes")
            continue

        filing_dt = _parse_optional_date(filing_dates[idx]) if idx < len(filing_dates) else None
        batch.items.append(
            SourceItem(
                doc_type="sec_filing",
                mime_type=mime_type,
                raw_bytes=doc_resp.content,
                source_uri=doc_url,
                filename=safe_name,
                locale_hint="en_US",
                relative_dir=f"edgar/{cik10}/{accession_no}",
                cik=cik10,
                accession_number=accession_no,
                form_type=form_type,
                filing_date=filing_dt,
            )
        )
        fetched_for_cik += 1


def fetch_edgar_batch(
    request: SourceRequest,
    settings: IngestDocsSettings,
    logger: structlog.typing.FilteringBoundLogger,
) -> SourceBatch:
    """Fetch primary HTML/PDF filings from SEC EDGAR under rate limits."""
    if not request.ciks:
        return SourceBatch()

    user_agent = require_sec_user_agent(settings)
    normalized_ciks = [_normalize_cik(raw_cik) for raw_cik in request.ciks]
    batch = SourceBatch()
    headers = {
        "User-Agent": user_agent,
        "Accept-Encoding": "gzip, deflate",
    }

    with RateLimitedClient(max_rps=settings.edgar_max_rps, headers=headers) as client:
        for cik10, cik_int in normalized_ciks:
            if batch.halted:
                break
            _process_cik_submissions(client, cik10, cik_int, request, batch, logger)

    return batch
