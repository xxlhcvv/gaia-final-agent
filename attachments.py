"""Turn a downloaded GAIA attachment into text (and, for images, a path for vision input)."""

from __future__ import annotations

import csv
import os

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
TEXT_LIMIT = 20_000


def _read_pdf(path: str) -> str:
    from pypdf import PdfReader

    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        pages.append(f"[page {i + 1}]\n{page.extract_text() or ''}")
    return "\n\n".join(pages)


def _read_docx(path: str) -> str:
    import docx

    document = docx.Document(path)
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)


def _read_xlsx(path: str) -> str:
    from openpyxl import load_workbook

    wb = load_workbook(path, data_only=True)
    parts = []
    for ws in wb.worksheets:
        parts.append(f"[sheet: {ws.title}]")
        for row in ws.iter_rows(values_only=True):
            if row is None or all(cell is None for cell in row):
                continue
            parts.append(" | ".join("" if cell is None else str(cell) for cell in row))
    return "\n".join(parts)


def _read_csv(path: str) -> str:
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        return "\n".join(" | ".join(row) for row in csv.reader(fh))


def _read_plain(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def extract_text(path: str) -> str:
    """Return the textual content of a local attachment (empty string for images)."""
    suffix = os.path.splitext(path)[1].lower()
    if suffix in IMAGE_SUFFIXES:
        return ""
    readers = {
        ".pdf": _read_pdf,
        ".docx": _read_docx,
        ".xlsx": _read_xlsx,
        ".xlsm": _read_xlsx,
        ".csv": _read_csv,
        ".txt": _read_plain,
        ".md": _read_plain,
        ".json": _read_plain,
        ".py": _read_plain,
    }
    reader = readers.get(suffix)
    if reader is None:
        return ""
    try:
        text = reader(path)
    except Exception as exc:  # noqa: BLE001 - attachment parsing must never abort the run
        return f"[could not parse attachment {os.path.basename(path)}: {exc}]"
    if len(text) > TEXT_LIMIT:
        text = text[:TEXT_LIMIT] + "\n...[truncated]"
    return text.strip()


def is_image(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMAGE_SUFFIXES
