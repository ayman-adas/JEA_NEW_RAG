"""Convert Excel spreadsheets (.xlsx, .xls) and CSV files into clean, semantic Markdown.

Each worksheet is transformed into:
1. Document and Sheet metadata headings.
2. A structured Markdown Table (giving LLMs and retrievers full tabular overview).
3. Explicit key-value record cards for each row (maximizing BM25 and dense vector retrieval accuracy).
"""

from __future__ import annotations

import csv
import logging
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("excel_converter")

_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


_MAX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024  # 100 MB zip-bomb guard


def _safe_xml_fromstring(raw: bytes) -> ET.Element:
    head = raw[:4096].upper()
    if b"<!DOCTYPE" in head or b"<!ENTITY" in head:
        raise ValueError("Unsafe XML construct (DOCTYPE/ENTITY) rejected")
    return ET.fromstring(raw)


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    text = str(val).strip()
    return re.sub(r"\s+", " ", text)


def _parse_xlsx(file_path: Path) -> Dict[str, List[List[str]]]:
    """Parse .xlsx into a dict of {sheet_name: [[row_cells]]}.
    Tries openpyxl if installed, otherwise uses pure-Python standard zipfile + XML.
    """
    # 1. Try openpyxl first if available
    try:
        import openpyxl  # type: ignore

        wb = openpyxl.load_workbook(file_path, data_only=True, read_only=True)
        sheets: Dict[str, List[List[str]]] = {}
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows: List[List[str]] = []
            for row in ws.iter_rows(values_only=True):
                cells = [_clean_str(c) for c in row]
                if any(cells):
                    rows.append(cells)
            if rows:
                sheets[sheet_name] = rows
        wb.close()
        if sheets:
            return sheets
    except Exception as exc:
        logger.debug("openpyxl parsing failed or unavailable (%s); falling back to native XML parser", exc)

    # 2. Pure Python standard library zipfile + XML parser (Zero Dependencies)
    sheets_data: Dict[str, List[List[str]]] = {}
    try:
        with zipfile.ZipFile(file_path, "r") as z:
            total_uncompressed = sum(info.file_size for info in z.infolist())
            if total_uncompressed > _MAX_UNCOMPRESSED_BYTES:
                raise ValueError(f"XLSX uncompressed size ({total_uncompressed}) exceeds safety limit")
            names = set(z.namelist())

            # Read shared strings table
            shared_strings: List[str] = []
            if "xl/sharedStrings.xml" in names:
                tree = _safe_xml_fromstring(z.read("xl/sharedStrings.xml"))
                for si in tree.findall(f".//{{{_NS}}}si"):
                    texts = [t.text or "" for t in si.findall(f".//{{{_NS}}}t")]
                    shared_strings.append("".join(texts).strip())

            # Read workbook sheet definitions
            sheet_meta: List[Tuple[str, str]] = []
            if "xl/workbook.xml" in names:
                tree = _safe_xml_fromstring(z.read("xl/workbook.xml"))
                for s in tree.findall(f".//{{{_NS}}}sheet"):
                    name = s.attrib.get("name", "Sheet")
                    rid = s.attrib.get(f"{{{_REL_NS}}}id") or s.attrib.get("id", "")
                    sheet_meta.append((name, rid))

            # Read relationships
            rel_map: Dict[str, str] = {}
            if "xl/_rels/workbook.xml.rels" in names:
                tree = _safe_xml_fromstring(z.read("xl/_rels/workbook.xml.rels"))
                for r in tree.findall(f".//{{{_PKG_REL_NS}}}Relationship"):
                    rel_map[r.attrib.get("Id", "")] = r.attrib.get("Target", "")

            # Parse each sheet
            for name, rid in sheet_meta:
                target = rel_map.get(rid, "")
                if not target:
                    continue
                if not target.startswith("xl/"):
                    target = f"xl/{target.lstrip('/')}"
                if target not in names:
                    continue

                ws_tree = _safe_xml_fromstring(z.read(target))
                rows_data: List[List[str]] = []
                for row in ws_tree.findall(f".//{{{_NS}}}row"):
                    row_cells: List[str] = []
                    for c in row.findall(f"{{{_NS}}}c"):
                        cell_type = c.attrib.get("t", "")
                        v_elem = c.find(f"{{{_NS}}}v")
                        val = ""
                        if cell_type == "s" and v_elem is not None and v_elem.text:
                            try:
                                idx = int(v_elem.text)
                                val = shared_strings[idx] if idx < len(shared_strings) else ""
                            except (ValueError, IndexError):
                                val = v_elem.text
                        elif cell_type == "inlineStr":
                            t_elem = c.find(f".//{{{_NS}}}t")
                            val = t_elem.text if t_elem is not None else ""
                        elif v_elem is not None and v_elem.text:
                            val = v_elem.text
                        row_cells.append(_clean_str(val))
                    if any(row_cells):
                        rows_data.append(row_cells)
                if rows_data:
                    sheets_data[name] = rows_data
    except Exception as exc:
        logger.error("Native XML parsing of %s failed: %s", file_path, exc)

    return sheets_data


def _parse_csv(file_path: Path) -> Dict[str, List[List[str]]]:
    """Parse CSV with automatic encoding and delimiter detection."""
    encodings = ["utf-8-sig", "utf-8", "cp1256", "iso-8859-6", "latin-1"]
    content: Optional[str] = None
    for enc in encodings:
        try:
            content = file_path.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue

    if not content:
        return {}

    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if not lines:
        return {}

    first_line = lines[0]
    delimiter = ","
    if "\t" in first_line:
        delimiter = "\t"
    elif ";" in first_line and first_line.count(";") > first_line.count(","):
        delimiter = ";"

    reader = csv.reader(lines, delimiter=delimiter)
    rows: List[List[str]] = []
    for r in reader:
        cleaned = [_clean_str(c) for c in r]
        if any(cleaned):
            rows.append(cleaned)

    return {file_path.stem: rows} if rows else {}


def convert_excel_to_markdown(file_path: Path, output_dir: Optional[Path] = None) -> Path:
    """Convert an Excel (.xlsx, .xls) or CSV file into a rich semantic Markdown file."""
    file_path = Path(file_path).resolve()
    ext = file_path.suffix.lower()

    if ext in (".xlsx", ".xlsm", ".xls"):
        sheets = _parse_xlsx(file_path)
    elif ext == ".csv":
        sheets = _parse_csv(file_path)
    else:
        raise ValueError(f"Unsupported spreadsheet format: {ext}")

    if not sheets:
        logger.warning("No tabular rows could be extracted from %s", file_path.name)
        # Create empty placeholder document
        md_text = f"# وثيقة جدولية: {file_path.stem}\n\n(ملف جدول بيانات فارغ أو لا يحتوي على صفوف بيانات مقروءة)"
    else:
        doc_title = file_path.stem.replace("_", " ").replace("-", " ")
        doc_parts: List[str] = [f"# وثيقة جدولية: {doc_title}\n"]

        for sheet_name, rows in sheets.items():
            if not rows:
                continue

            clean_sheet = sheet_name.replace("_", " ").replace("-", " ")
            doc_parts.append(f"\n## ورقة عمل: {clean_sheet}\n")

            # Determine headers from the first non-empty row
            header_row = rows[0]
            max_cols = max(len(r) for r in rows)
            headers: List[str] = []
            for i in range(max_cols):
                h = header_row[i] if i < len(header_row) and header_row[i] else f"العمود {i + 1}"
                headers.append(h)

            data_rows = rows[1:] if len(rows) > 1 else rows

            # 1. Build Markdown Table (Overview)
            table_lines: List[str] = []
            table_lines.append("| " + " | ".join(headers) + " |")
            table_lines.append("| " + " | ".join([":---"] * len(headers)) + " |")

            for r in data_rows:
                row_vals: List[str] = []
                for i in range(len(headers)):
                    val = r[i] if i < len(r) else ""
                    # Escape pipes in markdown table cells
                    safe_val = val.replace("|", "&#124;").replace("\n", " ")
                    row_vals.append(safe_val)
                table_lines.append("| " + " | ".join(row_vals) + " |")

            doc_parts.append("\n".join(table_lines))
            doc_parts.append("\n")

            # 2. Build Structured Key-Value Record Blocks (Optimal for semantic vector search & BM25)
            doc_parts.append(f"### سجلات وتفاصيل بيانات ورقة ({clean_sheet}):\n")
            for idx, r in enumerate(data_rows, start=1):
                first_meaningful_val = next((r[i] for i in range(len(r)) if r[i]), f"سجل {idx}")
                record_lines: List[str] = [f"#### [ورقة: {clean_sheet}] سجل {idx} - {first_meaningful_val}:"]
                for i, h in enumerate(headers):
                    val = r[i] if i < len(r) else ""
                    if val:
                        record_lines.append(f"• **{h}**: {val}")
                doc_parts.append("\n".join(record_lines))
                doc_parts.append("")

        md_text = "\n".join(doc_parts).strip()

    target_dir = Path(output_dir) if output_dir else file_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{file_path.stem}.md"
    out_path.write_text(md_text, encoding="utf-8")
    logger.info("Successfully converted Excel file %s -> %s (%d chars)", file_path.name, out_path.name, len(md_text))
    return out_path
