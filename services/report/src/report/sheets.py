import json
import time
from collections.abc import Callable
from typing import Any

import gspread
import structlog
from google.oauth2.service_account import Credentials
from gspread.exceptions import APIError
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from report.tables import Cell, Formula, Sheet

SCOPES = ("https://www.googleapis.com/auth/spreadsheets",)
MAX_ATTEMPTS = 6

_logger = structlog.get_logger("report.sheets")
_sleep = time.sleep


class SheetsConfigError(ValueError):
    """Raised when the service account JSON or sheet id is missing or malformed."""


def _is_rate_limited(exc: BaseException) -> bool:
    return isinstance(exc, APIError) and exc.code == 429


def _call[T](label: str, request: Callable[[], T]) -> T:
    retrying = Retrying(
        retry=retry_if_exception(_is_rate_limited),
        wait=wait_exponential(multiplier=1, min=1, max=60),
        stop=stop_after_attempt(MAX_ATTEMPTS),
        sleep=lambda seconds: _sleep(seconds),
        before_sleep=lambda state: _logger.warning(
            "sheets_rate_limited", request=label, attempt=state.attempt_number
        ),
        reraise=True,
    )
    return retrying(request)


def _text(value: str) -> str:
    return f"'{value}" if value else value


def _cell_value(cell: Cell) -> str | int | float | bool:
    if cell is None:
        return ""
    if isinstance(cell, Formula):
        return cell.text
    if isinstance(cell, str):
        return _text(cell)
    return cell


def _matrix(sheet: Sheet) -> list[list[str | int | float | bool]]:
    header: list[str | int | float | bool] = [_text(h) for h in sheet.headers]
    return [header, *[[_cell_value(c) for c in row] for row in sheet.rows]]


def _structure_requests(sheets: list[Sheet], existing: dict[str, int]) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    next_id = max(existing.values(), default=0) + 1
    ids: dict[str, int] = {}
    for sheet in sheets:
        if sheet.name in existing:
            ids[sheet.name] = existing[sheet.name]
            continue
        ids[sheet.name] = next_id
        requests.append({"addSheet": {"properties": {"sheetId": next_id, "title": sheet.name}}})
        next_id += 1
    for sheet in sheets:
        sheet_id = ids[sheet.name]
        requests.extend(
            [
                {
                    "repeatCell": {
                        "range": {"sheetId": sheet_id},
                        "cell": {},
                        "fields": "userEnteredValue",
                    }
                },
                {
                    "updateSheetProperties": {
                        "properties": {
                            "sheetId": sheet_id,
                            "gridProperties": {"frozenRowCount": 1},
                        },
                        "fields": "gridProperties.frozenRowCount",
                    }
                },
                {
                    "repeatCell": {
                        "range": {"sheetId": sheet_id, "startRowIndex": 0, "endRowIndex": 1},
                        "cell": {"userEnteredFormat": {"textFormat": {"bold": True}}},
                        "fields": "userEnteredFormat.textFormat.bold",
                    }
                },
            ]
        )
    return requests


def sync_sheets(sheets: list[Sheet], *, service_account_json: str, sheet_id: str) -> None:
    """Replace the tab contents in the shared sheet using exactly three API requests.

    Requests: one metadata read, one structural batchUpdate (add missing tabs, clear values,
    header format), one values batchUpdate. The service account JSON is parsed in memory only.
    """
    if not service_account_json.strip() or not sheet_id.strip():
        raise SheetsConfigError("GOOGLE_SERVICE_ACCOUNT_JSON and GOOGLE_SHEET_ID are required")
    try:
        info = json.loads(service_account_json)
        credentials = Credentials.from_service_account_info(info, scopes=list(SCOPES))
    except (ValueError, KeyError) as exc:
        raise SheetsConfigError(
            "GOOGLE_SERVICE_ACCOUNT_JSON is not a valid service account"
        ) from exc
    http = gspread.authorize(credentials).http_client

    metadata = _call(
        "metadata",
        lambda: http.fetch_sheet_metadata(sheet_id, {"fields": "sheets.properties(sheetId,title)"}),
    )
    existing = {
        str(entry["properties"]["title"]): int(entry["properties"]["sheetId"])
        for entry in metadata.get("sheets", [])
    }
    structure = {"requests": _structure_requests(sheets, existing)}
    _call("structure", lambda: http.batch_update(sheet_id, structure))
    values = {
        "valueInputOption": "USER_ENTERED",
        "data": [{"range": f"'{sheet.name}'!A1", "values": _matrix(sheet)} for sheet in sheets],
    }
    _call("values", lambda: http.values_batch_update(sheet_id, values))
