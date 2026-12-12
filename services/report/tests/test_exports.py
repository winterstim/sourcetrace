import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import pytest
import requests
from conftest import Seeder
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from gspread.http_client import HTTPClient
from openpyxl import load_workbook

import report.sheets as sheets_module
from report.excel import write_workbook
from report.repository import load_report_data
from report.sheets import SheetsConfigError, sync_sheets
from report.tables import SHEET_NAMES, Formula, Sheet, build_sheets, proof_url


def _service_account_json() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    return json.dumps(
        {
            "type": "service_account",
            "client_email": "bot@example-project.iam.gserviceaccount.com",
            "private_key": pem,
            "token_uri": "https://oauth2.googleapis.com/token",
        }
    )


def _response(status: int, body: dict[str, Any]) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode()
    response.headers["Content-Type"] = "application/json"
    return response


class FakeApi:
    """Replaces HTTPClient.request and records every call; optionally rate limits first."""

    def __init__(self, limit_first: int = 0, existing: tuple[str, ...] = ()) -> None:
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        self.limit_remaining = limit_first
        self.existing = existing

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def request(client: HTTPClient, method: str, endpoint: str, **kwargs: Any) -> Any:
            return self.handle(method, endpoint, **kwargs)

        monkeypatch.setattr(HTTPClient, "request", request)

    def handle(self, method: str, endpoint: str, **kwargs: Any) -> Any:
        self.calls.append((method, endpoint, kwargs.get("json")))
        if self.limit_remaining > 0:
            self.limit_remaining -= 1
            return self._fail()
        if method == "get":
            sheets = [
                {"properties": {"sheetId": index, "title": name}}
                for index, name in enumerate(self.existing)
            ]
            return _response(200, {"sheets": sheets})
        return _response(200, {})

    @staticmethod
    def _fail() -> Any:
        from gspread.exceptions import APIError

        raise APIError(
            _response(
                429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}
            )
        )


@pytest.fixture
def fast_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(sheets_module, "_sleep", slept.append)
    return slept


def _sample_sheets(seed: Seeder, conn: Any) -> list[Sheet]:
    seed.full_dataset()
    return build_sheets(load_report_data(conn), "https://site.example/")


def test_workbook_has_five_sheets_and_live_formulas(conn, seed: Seeder, tmp_path: Path) -> None:
    sheets = _sample_sheets(seed, conn)
    path = tmp_path / "report.xlsx"
    write_workbook(sheets, path)
    workbook = load_workbook(path)
    assert workbook.sheetnames == list(SHEET_NAMES)
    summary = workbook["Executive_Summary"]
    formulas = [summary.cell(row=r, column=3).value for r in range(2, summary.max_row + 1)]
    assert all(isinstance(f, str) and f.startswith("=") for f in formulas)
    assert formulas[0] == "=SUM(Verified_Facts!I:I)"
    assert formulas[1] == '=COUNTIFS(Verified_Facts!J:J,"document")'
    assert formulas[2] == '=COUNTIFS(Verified_Facts!J:J,"document",Verified_Facts!F:F,">=1")'
    assert "AVERAGE(Benchmark_Results!F:F)" in formulas[8]
    # Whole columns: no fixed row range that stops matching as the data grows.
    assert not any(re.search(r"[A-Z]+\d+:[A-Z]+\d+", f) for f in formulas)
    recon = workbook["Reconciliation_Audit"]
    assert recon["H2"].value == '=IF(C2=D2+E2,"PASS","FAIL")'
    facts = workbook["Verified_Facts"]
    assert facts.max_row == 4
    assert "[0.62, 0.81, 0.78, 0.84]" in {facts.cell(row=r, column=7).value for r in range(2, 5)}


def test_proof_url_follows_the_contract(conn, seed: Seeder) -> None:
    sheets = _sample_sheets(seed, conn)
    facts = next(s for s in sheets if s.name == "Verified_Facts")
    urls = [row[7] for row in facts.rows]
    assert all(isinstance(u, str) and u.startswith("https://site.example/#doc=") for u in urls)
    assert proof_url("", "d" * 64, 2, "a b[0]") == f"#doc={'d' * 64}&page=2&field=a%20b%5B0%5D"
    # A value without a page (registry metadata) has no empty page parameter.
    assert proof_url("", "d" * 64, None, "cik") == f"#doc={'d' * 64}&field=cik"


def test_text_cells_never_become_formulas(tmp_path: Path) -> None:
    sheet = Sheet(
        "Verified_Facts", ("v",), [['=HYPERLINK("http://evil")'], ["+1"], [Formula("=1+1")]]
    )
    path = tmp_path / "x.xlsx"
    write_workbook([sheet], path)
    worksheet = load_workbook(path)["Verified_Facts"]
    assert worksheet["A2"].data_type == "s"
    assert worksheet["A3"].data_type == "s"
    assert worksheet["A4"].data_type == "f"


def test_workbook_bytes_are_deterministic(conn, seed: Seeder, tmp_path: Path) -> None:
    sheets = _sample_sheets(seed, conn)
    write_workbook(sheets, tmp_path / "a.xlsx")
    write_workbook(sheets, tmp_path / "b.xlsx")
    assert (tmp_path / "a.xlsx").read_bytes() == (tmp_path / "b.xlsx").read_bytes()
    with zipfile.ZipFile(io.BytesIO((tmp_path / "a.xlsx").read_bytes())) as archive:
        assert {info.date_time for info in archive.infolist()} == {(2020, 1, 1, 0, 0, 0)}


def test_sheets_sync_uses_three_requests_and_writes_every_tab(
    conn, seed: Seeder, monkeypatch: pytest.MonkeyPatch, fast_sleep: list[float]
) -> None:
    sheets = _sample_sheets(seed, conn)
    api = FakeApi(existing=("Executive_Summary",))
    api.install(monkeypatch)
    sync_sheets(sheets, service_account_json=_service_account_json(), sheet_id="sheet123")
    assert len(api.calls) == 3
    assert [call[0] for call in api.calls] == ["get", "post", "post"]
    structure = api.calls[1][2]
    assert structure is not None
    adds = [r for r in structure["requests"] if "addSheet" in r]
    assert len(adds) == 4
    values = api.calls[2][2]
    assert values is not None
    assert [d["range"] for d in values["data"]] == [f"'{n}'!A1" for n in SHEET_NAMES]
    assert values["valueInputOption"] == "USER_ENTERED"
    summary_rows = values["data"][0]["values"]
    assert summary_rows[1][2].startswith("=SUM(")


def test_sheets_retry_on_429_then_succeed(
    conn, seed: Seeder, monkeypatch: pytest.MonkeyPatch, fast_sleep: list[float]
) -> None:
    sheets = _sample_sheets(seed, conn)
    api = FakeApi(limit_first=2)
    api.install(monkeypatch)
    sync_sheets(sheets, service_account_json=_service_account_json(), sheet_id="sheet123")
    assert len(api.calls) == 5
    assert len(fast_sleep) == 2


def test_sheets_give_up_after_repeated_429(
    conn, seed: Seeder, monkeypatch: pytest.MonkeyPatch, fast_sleep: list[float]
) -> None:
    from gspread.exceptions import APIError

    sheets = _sample_sheets(seed, conn)
    api = FakeApi(limit_first=100)
    api.install(monkeypatch)
    with pytest.raises(APIError):
        sync_sheets(sheets, service_account_json=_service_account_json(), sheet_id="s")
    assert len(api.calls) == sheets_module.MAX_ATTEMPTS


@pytest.mark.parametrize(
    ("raw", "sheet_id"),
    [("", "s"), ("{}", ""), ("not json", "s"), ('{"type": "service_account"}', "s")],
)
def test_sheets_config_errors_make_no_request(
    monkeypatch: pytest.MonkeyPatch, raw: str, sheet_id: str
) -> None:
    api = FakeApi()
    api.install(monkeypatch)
    with pytest.raises(SheetsConfigError):
        sync_sheets([], service_account_json=raw, sheet_id=sheet_id)
    assert api.calls == []


def test_sheets_never_write_credentials_to_disk(
    conn, seed: Seeder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fast_sleep: list[float]
) -> None:
    sheets = _sample_sheets(seed, conn)
    FakeApi().install(monkeypatch)
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.rglob("*"))
    sync_sheets(sheets, service_account_json=_service_account_json(), sheet_id="s")
    assert set(tmp_path.rglob("*")) == before


def test_workbook_timestamps_are_pinned(conn, seed: Seeder, tmp_path: Path) -> None:
    write_workbook(_sample_sheets(seed, conn), tmp_path / "a.xlsx")
    with zipfile.ZipFile(tmp_path / "a.xlsx") as archive:
        core = archive.read("docProps/core.xml").decode()
    stamps = re.findall(r">([0-9T:.Z-]+)</dcterms:(?:created|modified)>", core)
    assert stamps == ["2020-01-01T00:00:00Z"] * 2


def test_verified_values_count_distinct_extractions(
    report_settings, seed: Seeder, conn, tmp_path: Path
) -> None:
    doc = seed.document("a", pages=2)
    ext = seed.value(doc, "party.name", "X", page=1)
    seed.citation(ext, doc, 2, (0.2, 0.2, 0.3, 0.3))
    seed.value(doc, "party.id", "Y")
    sheets = build_sheets(load_report_data(conn), "https://s.example/")
    facts = next(s for s in sheets if s.name == "Verified_Facts")
    assert len(facts.rows) == 3
    assert sum(int(r[8]) for r in facts.rows if isinstance(r[8], int)) == 2
    from report.site_data import compute_metrics

    assert compute_metrics(load_report_data(conn)).verified_values == 2
    summary = next(s for s in sheets if s.name == "Executive_Summary")
    assert summary.rows[0][2].text == "=SUM(Verified_Facts!I:I)"


def test_verified_facts_sheet_says_where_each_value_comes_from() -> None:
    from datetime import UTC, datetime

    from report.models import Fact, ReportData
    from report.tables import build_sheets

    def fact(extraction_id: str, **overrides: object) -> Fact:
        base: dict[str, object] = {
            "extraction_id": extraction_id,
            "doc_id": "d" * 64,
            "doc_type": "sec_filing",
            "field_path": extraction_id,
            "value_raw": "v",
            "value_normalized": "v",
            "currency": None,
            "citation_id": "c",
            "page_num": 1,
            "bbox_norm": (0.1, 0.1, 0.2, 0.2),
            "match_method": "exact",
            "match_score": 1.0,
            "image_path": None,
            "verified_at": datetime(2026, 1, 1, tzinfo=UTC),
        }
        base.update(overrides)
        return Fact(**base)  # type: ignore[arg-type]

    data = ReportData(
        facts=[
            fact("a"),
            fact(
                "b",
                citation_id=None,
                page_num=None,
                bbox_norm=None,
                match_method=None,
                provenance="metadata",
                provenance_detail="SEC EDGAR metadata",
            ),
        ]
    )
    sheet = next(
        s for s in build_sheets(data, "https://example.test/") if s.name == "Verified_Facts"
    )
    assert sheet.headers[9:11] == ("source", "highlight")
    assert [row[9] for row in sheet.rows] == ["document", "SEC EDGAR metadata"]
    # Registry metadata has no page, so it never counts as a highlight of either kind.
    assert [row[10] for row in sheet.rows] == ["line", ""]
    assert sheet.headers[8] == "value_count"
