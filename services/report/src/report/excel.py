import io
import re
import zipfile
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font  # type: ignore[import-untyped]

from report.tables import Formula, Sheet

_FIXED_TIME = datetime(2020, 1, 1)
_FIXED_ZIP_TIME = (2020, 1, 1, 0, 0, 0)
_MODIFIED_RE = re.compile(rb"(<dcterms:modified[^>]*>)[^<]*(</dcterms:modified>)")
_FIXED_MODIFIED = rb"\g<1>2020-01-01T00:00:00Z\g<2>"


def _normalize_zip(path: Path) -> None:
    """Pin entry and modified timestamps so rebuilds are byte-identical."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as out:
        for info in source.infolist():
            entry = zipfile.ZipInfo(info.filename, date_time=_FIXED_ZIP_TIME)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = info.external_attr
            content = source.read(info.filename)
            if info.filename == "docProps/core.xml":
                content = _MODIFIED_RE.sub(_FIXED_MODIFIED, content)
            out.writestr(entry, content)
    path.write_bytes(buffer.getvalue())


def write_workbook(sheets: list[Sheet], path: Path) -> None:
    """Write the workbook with formulas intact and plain strings stored as text."""
    workbook = Workbook()
    workbook.remove(workbook.active)
    workbook.properties.creator = "SourceTrace"
    workbook.properties.created = _FIXED_TIME
    workbook.properties.modified = _FIXED_TIME
    # openpyxl cannot store cached formula results, so make Excel and Sheets compute on open.
    workbook.calculation.fullCalcOnLoad = True
    for sheet in sheets:
        worksheet = workbook.create_sheet(sheet.name)
        worksheet.append(list(sheet.headers))
        for cell in worksheet[1]:
            cell.font = Font(bold=True)
        worksheet.freeze_panes = "A2"
        for row_idx, row in enumerate(sheet.rows, start=2):
            for col_idx, value in enumerate(row, start=1):
                cell = worksheet.cell(row=row_idx, column=col_idx)
                if isinstance(value, Formula):
                    cell.value = value.text
                elif isinstance(value, str):
                    cell.value = value
                    cell.data_type = "s"
                else:
                    cell.value = value
        for idx, header in enumerate(sheet.headers, start=1):
            worksheet.column_dimensions[
                worksheet.cell(row=1, column=idx).column_letter
            ].width = max(14, len(header) + 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    _normalize_zip(path)
