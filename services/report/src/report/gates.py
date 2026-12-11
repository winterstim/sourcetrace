import re
from collections.abc import Iterator
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from openpyxl import load_workbook

from report.facts import is_cited
from report.images import page_asset_name
from report.labels import LINE_HIGHLIGHT_LABEL
from report.models import ReportData
from report.site_data import PAGES_SUBDIR
from report.tables import Cell, Formula, Sheet

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("service_account_json", re.compile(r'"type"\s*:\s*"service_account"')),
    ("private_key_field", re.compile(r'"private_key(?:_id)?"\s*:')),
    ("uri_password", re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s:/@]+:[^\s/@]+@")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}")),
    ("openai_style_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer_token", re.compile(r"\b[Bb]earer\s+[A-Za-z0-9._~+/=-]{16,}")),
)
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "email",
        re.compile(
            r"[A-Za-z0-9._%+-]+@(?!\d+x\.(?:png|jpe?g|webp|gif|svg)\b)"
            r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
        ),
    ),
    (
        "phone_number",
        re.compile(
            r"(?<![\w.-])(?:\+(?=(?:\D*\d){9,})\d{1,3}(?:[\s.-]\(?\d{1,4}\)?){2,5}|\+\d{8,15})"
            r"(?![\w-])"
            r"|\(\d{3}\)\s?\d{3}-\d{4}(?![\w-])"
            r"|(?<![\w.-])\d{3}-\d{3}-\d{4}(?![\w-])"
            r"|\btel:\+?[\d\s().-]{7,}"
            r"|\b(?:phone|tel|fax)\b[^\d\n]{0,10}\+?[\d\s().-]{7,}",
            re.IGNORECASE,
        ),
    ),
    ("iban", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b")),
    ("ssn", re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])")),
)
_TEXT_SUFFIXES = {".html", ".json", ".css", ".js", ".txt", ".md", ".svg", ".xml"}


@dataclass(slots=True, frozen=True)
class ScanPolicy:
    """Configured secret values plus exact PII matches known to be synthetic fixtures."""

    secrets: tuple[str, ...] = ()
    allowlist: frozenset[str] = frozenset()


@dataclass(slots=True, frozen=True)
class GateFailure:
    gate: str
    detail: str


class GateError(RuntimeError):
    """Raised when one or more pre-publish invariants fail; nothing is published."""

    def __init__(self, failures: list[GateFailure]) -> None:
        self.failures = failures
        summary = "; ".join(f"{f.gate}: {f.detail}" for f in failures[:10])
        super().__init__(f"{len(failures)} publish gate failure(s): {summary}")


def check_data(data: ReportData, *, min_verified_values: int = 1) -> list[GateFailure]:
    """Gates that depend only on database content."""
    failures: list[GateFailure] = []
    documents = len({fact.doc_id for fact in data.facts})
    verified = len({fact.extraction_id for fact in data.facts})
    if documents < 1 and min_verified_values > 0:
        failures.append(GateFailure("empty_site", "no document has a verified value to publish"))
    elif verified < min_verified_values:
        failures.append(
            GateFailure(
                "empty_site",
                f"{verified} verified value(s) is below the required minimum of "
                f"{min_verified_values}",
            )
        )
    for fact in data.facts:
        if fact.from_metadata:
            # Registry metadata has no page to highlight; it must name its source instead.
            if fact.citation_id is not None or not (fact.provenance_detail or "").strip():
                failures.append(
                    GateFailure(
                        "unverified_value",
                        f"{fact.doc_id[:12]} {fact.field_path} has inconsistent provenance",
                    )
                )
            continue
        if fact.citation_id is None or fact.match_method is None:
            failures.append(
                GateFailure(
                    "unverified_value", f"{fact.doc_id[:12]} {fact.field_path} has no citation"
                )
            )
        elif not is_cited(fact):
            failures.append(
                GateFailure(
                    "bbox_coverage",
                    f"{fact.doc_id[:12]} {fact.field_path} has no valid page or bbox_norm",
                )
            )
    for conflict in data.conflicts:
        failures.append(
            GateFailure(
                "unverified_value",
                f"{conflict.doc_id[:12]} {conflict.field_path} is verified and pending review",
            )
        )
    for batch in data.recon:
        if batch.status != "completed":
            continue
        holds = (
            batch.conservation_verified
            and batch.source_rows == batch.loaded_rows + batch.quarantined_rows
            and batch.source_rows == batch.loaded_actual + batch.quarantined_actual
        )
        if not holds:
            failures.append(
                GateFailure(
                    "conservation",
                    f"batch {batch.batch_id[:8]} source={batch.source_rows} "
                    f"loaded={batch.loaded_rows}/{batch.loaded_actual} "
                    f"quarantined={batch.quarantined_rows}/{batch.quarantined_actual}",
                )
            )
    return failures


def check_page_images(data: ReportData, site_dir: Path) -> list[GateFailure]:
    """Every cited page must have its WebP in the staged site."""
    failures: list[GateFailure] = []
    checked: set[tuple[str, int]] = set()
    for fact in data.facts:
        if not is_cited(fact):
            continue
        assert fact.page_num is not None
        key = (fact.doc_id, fact.page_num)
        if key in checked:
            continue
        checked.add(key)
        asset = site_dir / PAGES_SUBDIR / page_asset_name(*key)
        if not asset.is_file():
            failures.append(
                GateFailure("bbox_coverage", f"missing page image for {fact.doc_id[:12]} p{key[1]}")
            )
    return failures


def check_precision_labels(data: ReportData, site_dir: Path) -> list[GateFailure]:
    """A line-level highlight must be labelled as such on its document page.

    A box that covers a whole line must never read as an exact highlight on the number.
    """
    failures: list[GateFailure] = []
    seen: set[str] = set()
    for fact in data.facts:
        if not is_cited(fact) or fact.bbox_precision != "line" or fact.doc_id in seen:
            continue
        seen.add(fact.doc_id)
        page = site_dir / "docs" / f"{fact.doc_id}.html"
        if not page.is_file() or LINE_HIGHLIGHT_LABEL not in page.read_text(encoding="utf-8"):
            failures.append(
                GateFailure(
                    "bbox_precision",
                    f"{fact.doc_id[:12]} has line-level boxes but its page does not say so",
                )
            )
    return failures


def bundle_size(site_dir: Path) -> int:
    """Total bytes of every file below the staged site."""
    return sum(path.stat().st_size for path in site_dir.rglob("*") if path.is_file())


def check_size(total_bytes: int, limit: int) -> list[GateFailure]:
    if total_bytes >= limit:
        return [GateFailure("bundle_size", f"{total_bytes} bytes is not below {limit}")]
    return []


def _scan_text(label: str, text: str, policy: ScanPolicy) -> Iterator[GateFailure]:
    for name, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            yield GateFailure("secret_scan", f"{label}: matches {name}")
    for name, pattern in _PII_PATTERNS:
        if any(m.group(0) not in policy.allowlist for m in pattern.finditer(text)):
            yield GateFailure("pii_scan", f"{label}: matches {name}")
    for secret in policy.secrets:
        if secret and secret in text:
            yield GateFailure("secret_scan", f"{label}: contains a configured secret value")


def scan_site(site_dir: Path, policy: ScanPolicy) -> list[GateFailure]:
    """Scan every text file in the staged site."""
    failures: list[GateFailure] = []
    for path in sorted(site_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in _TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="replace")
            failures.extend(_scan_text(str(path.relative_to(site_dir)), text, policy))
    return failures


def scan_workbook(path: Path, policy: ScanPolicy) -> list[GateFailure]:
    """Scan every string cell of the staged workbook."""
    failures: list[GateFailure] = []
    workbook = load_workbook(path, read_only=True)
    try:
        for worksheet in workbook.worksheets:
            for row in worksheet.iter_rows(values_only=True):
                for value in row:
                    if isinstance(value, str):
                        failures.extend(_scan_text(f"{path.name}:{worksheet.title}", value, policy))
    finally:
        workbook.close()
    return failures


def scan_sheets(sheets: list[Sheet], policy: ScanPolicy) -> list[GateFailure]:
    """Scan the tab contents that will be sent to Google Sheets."""
    failures: list[GateFailure] = []
    for sheet in sheets:
        for row in sheet.rows:
            for cell in row:
                text = _cell_text(cell)
                if text:
                    failures.extend(_scan_text(f"sheets:{sheet.name}", text, policy))
    return failures


def _cell_text(cell: Cell) -> str:
    if isinstance(cell, Formula):
        return cell.text
    return cell if isinstance(cell, str) else ""


class _LinkCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if value is None:
                continue
            if name == "id":
                self.ids.add(value)
            elif name in ("href", "src"):
                self.links.append(value)


def check_internal_links(site_dir: Path) -> list[GateFailure]:
    """Every relative href/src must exist and every #fragment must match an id in its page."""
    pages: dict[Path, _LinkCollector] = {}
    for path in sorted(p.resolve() for p in site_dir.rglob("*.html")):
        collector = _LinkCollector()
        collector.feed(path.read_text(encoding="utf-8"))
        pages[path] = collector
    failures: list[GateFailure] = []
    for path, collector in pages.items():
        label = path.relative_to(site_dir.resolve()).as_posix()
        for link in collector.links:
            parts = urlsplit(link)
            if parts.scheme or parts.netloc:
                continue
            target = path if not parts.path else (path.parent / unquote(parts.path)).resolve()
            if not target.is_file():
                failures.append(GateFailure("internal_links", f"{label}: {link} does not exist"))
                continue
            if parts.fragment and target.suffix == ".html":
                known = pages.get(target)
                if known is None or unquote(parts.fragment) not in known.ids:
                    failures.append(
                        GateFailure("internal_links", f"{label}: {link} has no matching id")
                    )
    return failures


def check_site_base_url(settings_env: str, base_url: str) -> list[GateFailure]:
    """Publishing runs must give proof_url a real site address."""
    if settings_env != "local" and not base_url.strip():
        return [GateFailure("site_base_url", "SITE_BASE_URL is empty on a publishing run")]
    return []


def raise_on_failures(failures: list[GateFailure]) -> None:
    """Raise GateError listing every failure, or return when there are none."""
    unique = list(dict.fromkeys(failures))
    if unique:
        raise GateError(unique)
