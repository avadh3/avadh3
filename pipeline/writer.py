"""Write extracted table data to an Excel workbook."""

from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


_HEADER_FILL = PatternFill(start_color="1F3864", end_color="1F3864", fill_type="solid")
_HEADER_FONT = Font(bold=True, color="FFFFFF", size=11)
_ALT_FILL = PatternFill(start_color="DCE6F1", end_color="DCE6F1", fill_type="solid")


def write_excel(
    headers: list[str],
    rows: list[list[str]],
    output_path: str | Path,
    sheet_name: str = "Gujarati Data",
) -> None:
    """Write headers + rows to an .xlsx file with basic formatting."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name

    # --- Header row ---
    for col_idx, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.font = _HEADER_FONT
        cell.fill = _HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    ws.row_dimensions[1].height = 28

    # --- Data rows ---
    for row_idx, row in enumerate(rows, start=2):
        fill = _ALT_FILL if row_idx % 2 == 0 else None
        for col_idx, value in enumerate(row, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            if fill:
                cell.fill = fill

    # --- Column widths (auto-size, capped) ---
    for col_cells in ws.columns:
        col_letter = get_column_letter(col_cells[0].column)
        max_len = max(
            (len(str(c.value)) if c.value is not None else 0 for c in col_cells),
            default=10,
        )
        ws.column_dimensions[col_letter].width = min(max_len + 4, 40)

    # --- Freeze header row ---
    ws.freeze_panes = "A2"

    wb.save(output_path)
    print(f"  Saved → {output_path}  ({len(rows)} rows, {len(headers)} columns)")
