"""Office document & structured export (.docx, .xlsx, .pdf, .csv, .md, .txt) for Ecphory."""
from __future__ import annotations

import csv
import io
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

ExportFormat = Literal["docx", "xlsx", "pdf", "csv", "md", "txt"]

EXPORT_MIME_TYPES: dict[str, str] = {
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "pdf": "application/pdf",
    "csv": "text/csv; charset=utf-8",
    "md": "text/markdown; charset=utf-8",
    "txt": "text/plain; charset=utf-8",
}

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_PURE_NUMBER_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
_PERCENT_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*%$")
_CURRENCY_RE = re.compile(r"^([¥￥$€£])\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)$")
_ISO_DATE_RE = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
_INLINE_MD_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")


@dataclass
class SheetData:
    name: str
    headers: list[str]
    rows: list[list[Any]] = field(default_factory=list)


def sanitize_filename(name: str, ext: str) -> str:
    clean = re.sub(r'[\\/:*?"<>|\r\n]+', "_", (name or "").strip())
    clean = re.sub(r"\s+", " ", clean).strip(" .")
    if not clean:
        clean = "ecphory-document"
    clean = clean[:80]
    suffix = ext if ext.startswith(".") else f".{ext}"
    if not clean.lower().endswith(suffix.lower()):
        clean += suffix
    return clean


def sanitize_spreadsheet_text(value: str) -> str:
    """
    Defend against CSV/Excel formula injection (DDE / =HYPERLINK / =CMD etc.):
    Prefix untrusted text starting with formula-trigger characters unless it is a benign plain number.
    """
    if not value:
        return ""
    stripped = value.lstrip(" ")
    if stripped and stripped[0] in _FORMULA_PREFIXES:
        if _PURE_NUMBER_RE.match(stripped):
            return value
        return "'" + value
    return value


def parse_spreadsheet_cell(value: Any) -> tuple[Any, str | None]:
    """
    Convert a raw cell value into a safe typed Excel value + optional openpyxl number_format.
    Untrusted formula strings are ALWAYS neutralized into safe plain strings.
    """
    if value is None:
        return "", None
    if isinstance(value, bool):
        return ("是" if value else "否"), None
    if isinstance(value, (int, float)):
        if isinstance(value, int):
            return value, "#,##0"
        return value, "#,##0.##"
    if isinstance(value, datetime):
        return value, "yyyy-mm-dd hh:mm"
    if isinstance(value, date):
        return value, "yyyy-mm-dd"

    text = str(value).strip()
    if not text:
        return "", None

    # 1. Explicit formula strings are NEVER allowed as executable formulas!
    if text[0] in ("=", "@", "\t", "\r"):
        return "'" + text, "@"

    # 2. ISO date
    m_date = _ISO_DATE_RE.match(text)
    if m_date:
        try:
            d = date(int(m_date.group(1)), int(m_date.group(2)), int(m_date.group(3)))
            return d, "yyyy-mm-dd"
        except ValueError:
            pass

    # 3. Percentage
    m_pct = _PERCENT_RE.match(text)
    if m_pct:
        try:
            return float(m_pct.group(1)) / 100.0, "0.00%"
        except ValueError:
            pass

    # 4. Currency
    m_cur = _CURRENCY_RE.match(text)
    if m_cur:
        sym = "¥" if m_cur.group(1) in ("¥", "￥") else m_cur.group(1)
        try:
            num = float(m_cur.group(2).replace(",", ""))
            return num, f'"{sym}"#,##0.00'
        except ValueError:
            pass

    # 5. Plain numeric (positive or negative) — PRESERVE leading-zero strings & long IDs as text (Issue 10)!
    if _PURE_NUMBER_RE.match(text):
        raw_num = text.replace(",", "")
        unsigned = raw_num.lstrip("+-")
        # Preserve leading-zero identifiers (e.g. "00123", "0123", "00001" — student IDs, zip codes, SKUs)
        if len(unsigned) >= 2 and unsigned[0] == "0" and unsigned[1].isdigit():
            return text, "@"
        # Preserve long integer IDs (>= 12 digits, e.g. order IDs / phone / bank / ID cards) without Excel float precision loss
        if "." not in unsigned and len(unsigned) >= 12:
            return text, "@"
        try:
            if "." in raw_num:
                return float(raw_num), "#,##0.##"
            return int(raw_num), "#,##0"
        except ValueError:
            pass

    # 6. Remaining text: guard against + / - leading formula triggers
    safe_text = sanitize_spreadsheet_text(text)
    return safe_text, "@" if safe_text.startswith("'") else None


def _split_md_table_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [cell.strip().replace("\\|", "|") for cell in s.split("|")]


def extract_markdown_tables(markdown_text: str) -> list[SheetData]:
    """Extract all Markdown pipe tables into SheetData objects."""
    lines = (markdown_text or "").splitlines()
    tables: list[SheetData] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if "|" in line and i + 1 < len(lines) and _MD_TABLE_SEP_RE.match(lines[i + 1]):
            headers = _split_md_table_row(line)
            rows: list[list[Any]] = []
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                row = _split_md_table_row(lines[i])
                if len(row) < len(headers):
                    row.extend([""] * (len(headers) - len(row)))
                rows.append(row[: len(headers)])
                i += 1
            if headers:
                tables.append(SheetData(name=f"表格{len(tables) + 1}", headers=headers, rows=rows))
            continue
        i += 1
    return tables


# --- Lightweight Markdown Block Parser (shared by Word & PDF exporters) ---


def _parse_markdown_blocks(markdown_text: str) -> list[dict[str, Any]]:
    lines = (markdown_text or "").splitlines()
    blocks: list[dict[str, Any]] = []
    i = 0
    in_code = False
    code_lines: list[str] = []

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if stripped.startswith("```"):
            if in_code:
                blocks.append({"type": "code", "text": "\n".join(code_lines)})
                code_lines = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue

        if in_code:
            code_lines.append(raw)
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if re.fullmatch(r"[-*_]{3,}", stripped):
            blocks.append({"type": "hr"})
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if hm:
            blocks.append({"type": "heading", "level": len(hm.group(1)), "text": hm.group(2).strip()})
            i += 1
            continue

        # Markdown Table
        if "|" in raw and i + 1 < len(lines) and _MD_TABLE_SEP_RE.match(lines[i + 1]):
            headers = _split_md_table_row(raw)
            rows: list[list[str]] = []
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                r = _split_md_table_row(lines[i])
                if len(r) < len(headers):
                    r.extend([""] * (len(headers) - len(r)))
                rows.append(r[: len(headers)])
                i += 1
            blocks.append({"type": "table", "headers": headers, "rows": rows})
            continue

        # Bullet list
        bm = re.match(r"^[-*•]\s+(.+)$", stripped)
        if bm:
            items = [bm.group(1).strip()]
            i += 1
            while i < len(lines):
                bm2 = re.match(r"^[-*•]\s+(.+)$", lines[i].strip())
                if not bm2:
                    break
                items.append(bm2.group(1).strip())
                i += 1
            blocks.append({"type": "bullet_list", "items": items})
            continue

        # Numbered list
        nm = re.match(r"^\d+[.)、]\s+(.+)$", stripped)
        if nm:
            items = [nm.group(1).strip()]
            i += 1
            while i < len(lines):
                nm2 = re.match(r"^\d+[.)、]\s+(.+)$", lines[i].strip())
                if not nm2:
                    break
                items.append(nm2.group(1).strip())
                i += 1
            blocks.append({"type": "numbered_list", "items": items})
            continue

        # Blockquote
        if stripped.startswith(">"):
            q_lines = [stripped.lstrip("> ").strip()]
            i += 1
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip("> ").strip())
                i += 1
            blocks.append({"type": "quote", "text": "\n".join(q_lines)})
            continue

        # Regular paragraph (merge consecutive plain lines)
        p_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("```")
                or nxt.startswith(">")
                or re.match(r"^[-*•]\s+", nxt)
                or re.match(r"^\d+[.)、]\s+", nxt)
                or ("|" in lines[i] and i + 1 < len(lines) and _MD_TABLE_SEP_RE.match(lines[i + 1]))
            ):
                break
            p_lines.append(nxt)
            i += 1
        blocks.append({"type": "paragraph", "text": "\n".join(p_lines)})

    if in_code and code_lines:
        blocks.append({"type": "code", "text": "\n".join(code_lines)})
    return blocks


def _split_inline_runs(text: str) -> list[tuple[str, str]]:
    """Split text into [(kind, content), ...] where kind is 'plain' | 'bold' | 'code'."""
    out: list[tuple[str, str]] = []
    pos = 0
    for m in _INLINE_MD_RE.finditer(text or ""):
        if m.start() > pos:
            out.append(("plain", text[pos : m.start()]))
        tok = m.group(1)
        if tok.startswith("**") and tok.endswith("**"):
            out.append(("bold", tok[2:-2]))
        elif tok.startswith("`") and tok.endswith("`"):
            out.append(("code", tok[1:-1]))
        else:
            out.append(("plain", tok))
        pos = m.end()
    if pos < len(text or ""):
        out.append(("plain", text[pos:]))
    return out or [("plain", "")]


def strip_markdown_to_plain_text(markdown_text: str) -> str:
    text = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", markdown_text or "")
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.M)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return text.strip()


# --- Word (.docx) Exporter ---


def _apply_docx_run_font(run: Any, *, font_name: str = "Microsoft YaHei", size_pt: float | None = None, bold: bool = False) -> None:
    from docx.oxml.ns import qn
    from docx.shared import Pt

    run.bold = bold
    run.font.name = font_name
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        from docx.oxml import OxmlElement

        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:eastAsia"), font_name)
    rfonts.set(qn("w:ascii"), font_name)
    rfonts.set(qn("w:hAnsi"), font_name)


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def export_docx_bytes(title: str, markdown_content: str) -> bytes:
    from docx import Document
    from docx.shared import Cm, Pt, RGBColor

    doc = Document()
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(2.2)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Microsoft YaHei"
    normal_style.font.size = Pt(10.5)
    normal_style.paragraph_format.line_spacing = 1.35
    normal_style.paragraph_format.space_after = Pt(6)

    blocks = _parse_markdown_blocks(markdown_content)
    has_top_h1 = bool(blocks and blocks[0]["type"] == "heading" and blocks[0]["level"] == 1)
    if title.strip() and not has_top_h1:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(10)
        run = p.add_run(title.strip())
        _apply_docx_run_font(run, size_pt=18, bold=True)

    heading_sizes = {1: 17, 2: 14, 3: 12, 4: 11}

    def _add_inline_runs(paragraph: Any, text: str, *, base_size: float = 10.5) -> None:
        for kind, seg in _split_inline_runs(text):
            if not seg:
                continue
            r = paragraph.add_run(seg)
            if kind == "bold":
                _apply_docx_run_font(r, size_pt=base_size, bold=True)
            elif kind == "code":
                _apply_docx_run_font(r, font_name="Consolas", size_pt=max(9.0, base_size - 1))
                r.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
            else:
                _apply_docx_run_font(r, size_pt=base_size, bold=False)

    for blk in blocks:
        btype = blk["type"]
        if btype == "heading":
            lvl = min(4, max(1, int(blk["level"])))
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10 if lvl <= 2 else 7)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(blk["text"])
            _apply_docx_run_font(r, size_pt=heading_sizes[lvl], bold=True)
        elif btype == "paragraph":
            p = doc.add_paragraph()
            _add_inline_runs(p, blk["text"])
        elif btype == "quote":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            r = p.add_run(blk["text"])
            _apply_docx_run_font(r, size_pt=10.0)
            r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        elif btype == "code":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            r = p.add_run(blk["text"])
            _apply_docx_run_font(r, font_name="Consolas", size_pt=9.5)
        elif btype == "bullet_list":
            for item in blk["items"]:
                p = doc.add_paragraph(style="List Bullet")
                p.paragraph_format.space_after = Pt(3)
                _add_inline_runs(p, item)
        elif btype == "numbered_list":
            for item in blk["items"]:
                p = doc.add_paragraph(style="List Number")
                p.paragraph_format.space_after = Pt(3)
                _add_inline_runs(p, item)
        elif btype == "table":
            headers = blk["headers"]
            rows = blk["rows"]
            if not headers:
                continue
            tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
            tbl.style = "Table Grid"
            tbl.autofit = True
            for ci, h_text in enumerate(headers):
                cell = tbl.rows[0].cells[ci]
                cell.text = ""
                _set_cell_shading(cell, "F0F2F5")
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(2)
                r = p.add_run(h_text)
                _apply_docx_run_font(r, size_pt=9.5, bold=True)
            for ri, row in enumerate(rows, start=1):
                for ci in range(len(headers)):
                    cell = tbl.rows[ri].cells[ci]
                    cell.text = ""
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_after = Pt(2)
                    val = row[ci] if ci < len(row) else ""
                    _add_inline_runs(p, str(val), base_size=9.5)
            sp = doc.add_paragraph()
            sp.paragraph_format.space_after = Pt(4)
        elif btype == "hr":
            p = doc.add_paragraph("────────────────────────────────────────")
            p.paragraph_format.space_after = Pt(6)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# --- Excel (.xlsx) Exporter ---


def _display_width(text: str) -> float:
    w = 0.0
    for ch in text:
        w += 2.05 if ord(ch) > 127 else 1.05
    return w


def _safe_sheet_title(name: str, existing: set[str]) -> str:
    clean = re.sub(r"[\\/*?:\[\]]+", "_", (name or "工作表").strip())[:28] or "工作表"
    candidate = clean
    idx = 2
    while candidate in existing:
        candidate = f"{clean[:24]}_{idx}"
        idx += 1
    existing.add(candidate)
    return candidate


def export_xlsx_bytes(
    title: str,
    *,
    sheets: list[SheetData] | None = None,
    markdown_content: str = "",
) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    sheet_list = list(sheets or [])
    if not sheet_list and markdown_content:
        sheet_list = extract_markdown_tables(markdown_content)
    if not sheet_list:
        lines = [ln.strip() for ln in (markdown_content or "").splitlines() if ln.strip()]
        sheet_list = [
            SheetData(
                name=title[:24] or "导出内容",
                headers=["序号", "内容"],
                rows=[[idx, ln] for idx, ln in enumerate(lines, start=1)],
            )
        ]

    wb = Workbook()
    wb.remove(wb.active)

    header_font = Font(name="Microsoft YaHei", size=10, bold=True, color="1F2328")
    body_font = Font(name="Microsoft YaHei", size=10, color="1F2328")
    header_fill = PatternFill(start_color="EEF1F4", end_color="EEF1F4", fill_type="solid")
    zebra_fill = PatternFill(start_color="FAFAFB", end_color="FAFAFB", fill_type="solid")
    thin_side = Side(style="thin", color="D0D7DE")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    used_names: set[str] = set()
    for sheet_spec in sheet_list:
        ws = wb.create_sheet(title=_safe_sheet_title(sheet_spec.name, used_names))
        headers = [sanitize_spreadsheet_text(str(h)) for h in (sheet_spec.headers or [])]
        col_count = max(len(headers), max((len(r) for r in sheet_spec.rows), default=0), 1)
        if len(headers) < col_count:
            headers.extend([f"列{i}" for i in range(len(headers) + 1, col_count + 1)])

        col_widths = [max(10.0, min(42.0, _display_width(h) + 4.0)) for h in headers]

        # Header row
        for ci, h_val in enumerate(headers, start=1):
            cell = ws.cell(row=1, column=ci, value=h_val)
            cell.font = header_font
            cell.fill = header_fill
            cell.border = border
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.row_dimensions[1].height = 24

        # Data rows
        for ri, row in enumerate(sheet_spec.rows, start=2):
            for ci in range(1, col_count + 1):
                raw_val = row[ci - 1] if ci - 1 < len(row) else ""
                typed_val, num_fmt = parse_spreadsheet_cell(raw_val)
                cell = ws.cell(row=ri, column=ci, value=typed_val)
                cell.font = body_font
                cell.border = border
                if ri % 2 == 1:
                    cell.fill = zebra_fill
                if num_fmt:
                    cell.number_format = num_fmt
                is_numeric = isinstance(typed_val, (int, float))
                cell.alignment = Alignment(
                    horizontal="right" if is_numeric else "left",
                    vertical="center",
                    wrap_text=True,
                )
                disp = str(raw_val if raw_val is not None else "")
                longest_line = max((len(ln) for ln in disp.splitlines()), default=0)
                col_widths[ci - 1] = max(
                    col_widths[ci - 1],
                    min(46.0, _display_width(disp[: min(longest_line, 44)]) + 3.5),
                )

        for ci, width in enumerate(col_widths, start=1):
            ws.column_dimensions[get_column_letter(ci)].width = round(width, 1)

        ws.freeze_panes = "A2"
        last_col = get_column_letter(col_count)
        last_row = max(1, len(sheet_spec.rows) + 1)
        ws.auto_filter.ref = f"A1:{last_col}{last_row}"

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# --- PDF (.pdf) Exporter with Windows CJK Font Embedding ---


def _find_cjk_fonts() -> tuple[Path | None, Path | None]:
    """Locate a reliable CJK TTF/TTC font pair (regular, bold) on the local machine."""
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates = [
        (win_fonts / "Deng.ttf", win_fonts / "Dengb.ttf"),
        (win_fonts / "simhei.ttf", win_fonts / "simhei.ttf"),
        (win_fonts / "msyh.ttc", win_fonts / "msyhbd.ttc"),
        (win_fonts / "simsun.ttc", win_fonts / "simsun.ttc"),
        (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")),
        (Path("/System/Library/Fonts/PingFang.ttc"), Path("/System/Library/Fonts/PingFang.ttc")),
    ]
    for reg, bold in candidates:
        if reg.is_file():
            return reg, (bold if bold.is_file() else reg)
    return None, None


def export_pdf_bytes(title: str, markdown_content: str) -> bytes:
    from fpdf import FPDF
    from fpdf.fonts import FontFace

    reg_font, bold_font = _find_cjk_fonts()

    class _EcphoryPDF(FPDF):
        def footer(self):
            self.set_y(-13)
            self.set_font(self._ce_font_family, size=8.5)
            self.set_text_color(130, 130, 130)
            self.cell(0, 8, f"第 {self.page_no()} 页", align="C")

    pdf = _EcphoryPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(18, 18, 18)

    if reg_font is not None:
        family = "CE_CJK"
        pdf.add_font(family, style="", fname=str(reg_font))
        pdf.add_font(family, style="B", fname=str(bold_font or reg_font))
        pdf._ce_font_family = family
    else:
        pdf._ce_font_family = "Helvetica"

    pdf.add_page()
    pdf.set_text_color(28, 31, 35)

    blocks = _parse_markdown_blocks(markdown_content)
    has_top_h1 = bool(blocks and blocks[0]["type"] == "heading" and blocks[0]["level"] == 1)

    if title.strip() and not has_top_h1:
        pdf.set_font(pdf._ce_font_family, style="B", size=17)
        pdf.multi_cell(0, 9.5, title.strip(), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    heading_sizes = {1: 16, 2: 13.5, 3: 11.5, 4: 10.5}

    def _write_rich_line(text: str, *, size: float = 10.5, indent_mm: float = 0.0, prefix: str = "") -> None:
        if indent_mm > 0:
            pdf.set_x(pdf.l_margin + indent_mm)
        usable_w = pdf.epw - indent_mm
        if prefix:
            pdf.set_font(pdf._ce_font_family, style="B", size=size)
            plain_body = "".join(seg for _, seg in _split_inline_runs(text))
            pdf.multi_cell(usable_w, 6.2, f"{prefix}{plain_body}", new_x="LMARGIN", new_y="NEXT")
            return
        runs = _split_inline_runs(text)
        has_bold = any(k == "bold" for k, _ in runs)
        if not has_bold:
            pdf.set_font(pdf._ce_font_family, style="", size=size)
            pdf.multi_cell(usable_w, 6.2, "".join(seg for _, seg in runs), new_x="LMARGIN", new_y="NEXT")
            return
        # Render inline bold segments cleanly using fpdf2 markdown mode (safe escaped)
        pdf.set_font(pdf._ce_font_family, style="", size=size)
        parts: list[str] = []
        for kind, seg in runs:
            safe_seg = seg.replace("**", "")
            if kind == "bold":
                parts.append(f"**{safe_seg}**")
            else:
                parts.append(safe_seg)
        pdf.multi_cell(usable_w, 6.2, "".join(parts), markdown=True, new_x="LMARGIN", new_y="NEXT")

    for blk in blocks:
        btype = blk["type"]
        if btype == "heading":
            lvl = min(4, max(1, int(blk["level"])))
            pdf.ln(3 if lvl <= 2 else 2)
            pdf.set_font(pdf._ce_font_family, style="B", size=heading_sizes[lvl])
            pdf.multi_cell(0, 7.8, blk["text"], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
        elif btype == "paragraph":
            _write_rich_line(blk["text"], size=10.5)
            pdf.ln(2.2)
        elif btype == "quote":
            pdf.set_text_color(85, 90, 96)
            _write_rich_line(blk["text"], size=9.8, indent_mm=5.0, prefix="│ ")
            pdf.set_text_color(28, 31, 35)
            pdf.ln(2.0)
        elif btype == "code":
            pdf.set_fill_color(245, 246, 248)
            pdf.set_font(pdf._ce_font_family, style="", size=9.2)
            pdf.multi_cell(0, 5.5, blk["text"], fill=True, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2.5)
        elif btype == "bullet_list":
            for item in blk["items"]:
                _write_rich_line(item, size=10.2, indent_mm=4.0, prefix="• ")
            pdf.ln(2.0)
        elif btype == "numbered_list":
            for idx, item in enumerate(blk["items"], start=1):
                _write_rich_line(item, size=10.2, indent_mm=4.0, prefix=f"{idx}. ")
            pdf.ln(2.0)
        elif btype == "table":
            headers = blk["headers"]
            rows = blk["rows"]
            if not headers:
                continue
            pdf.set_font(pdf._ce_font_family, style="", size=9.2)
            hdr_style = FontFace(emphasis="BOLD", fill_color=(238, 241, 244))
            # Distribute column widths proportionally within page width so tables NEVER overflow!
            weights = [max(4.0, min(26.0, _display_width(h))) for h in headers]
            for row in rows[:30]:
                for ci in range(min(len(headers), len(row))):
                    weights[ci] = max(weights[ci], min(28.0, _display_width(str(row[ci])[:28])))
            total_w = sum(weights) or 1.0
            col_widths = tuple(round((w / total_w) * pdf.epw, 2) for w in weights)
            with pdf.table(
                col_widths=col_widths,
                headings_style=hdr_style,
                line_height=5.6,
                padding=2.0,
                borders_layout="ALL",
            ) as table:
                hrow = table.row()
                for h_val in headers:
                    hrow.cell(str(h_val))
                for row in rows:
                    drow = table.row()
                    for ci in range(len(headers)):
                        drow.cell(str(row[ci]) if ci < len(row) else "")
            pdf.ln(3.5)
        elif btype == "hr":
            y = pdf.get_y() + 2
            pdf.set_draw_color(210, 214, 220)
            pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
            pdf.ln(5)

    return bytes(pdf.output())


# --- CSV (.csv) Exporter ---


def export_csv_bytes(
    *,
    sheets: list[SheetData] | None = None,
    markdown_content: str = "",
) -> bytes:
    sheet_list = list(sheets or [])
    if not sheet_list and markdown_content:
        sheet_list = extract_markdown_tables(markdown_content)
    if not sheet_list:
        lines = [ln.strip() for ln in (markdown_content or "").splitlines() if ln.strip()]
        sheet_list = [
            SheetData(name="导出", headers=["序号", "内容"], rows=[[i, ln] for i, ln in enumerate(lines, start=1)])
        ]

    target = sheet_list[0]
    sio = io.StringIO()
    writer = csv.writer(sio)
    writer.writerow([sanitize_spreadsheet_text(str(h)) for h in target.headers])
    for row in target.rows:
        safe_row = [sanitize_spreadsheet_text(str(v if v is not None else "")) for v in row]
        writer.writerow(safe_row)
    # UTF-8 BOM ensures Excel on Windows displays Chinese characters properly without garbling.
    return ("\ufeff" + sio.getvalue()).encode("utf-8")


# --- Unified Export Entry Point ---


def export_document_bytes(
    fmt: ExportFormat,
    *,
    title: str = "Ecphory 导出文档",
    markdown_content: str = "",
    sheets: list[SheetData] | None = None,
) -> tuple[str, str, bytes]:
    fmt_clean = fmt.lower().strip()
    if fmt_clean not in EXPORT_MIME_TYPES:
        raise ValueError(f"不支持的导出格式：{fmt}（支持 docx / xlsx / pdf / csv / md / txt）")

    filename = sanitize_filename(title or "Ecphory文档", fmt_clean)
    mime = EXPORT_MIME_TYPES[fmt_clean]

    if fmt_clean == "docx":
        raw = export_docx_bytes(title, markdown_content)
    elif fmt_clean == "xlsx":
        raw = export_xlsx_bytes(title, sheets=sheets, markdown_content=markdown_content)
    elif fmt_clean == "pdf":
        raw = export_pdf_bytes(title, markdown_content)
    elif fmt_clean == "csv":
        raw = export_csv_bytes(sheets=sheets, markdown_content=markdown_content)
    elif fmt_clean == "md":
        body = markdown_content.strip()
        if title.strip() and not body.startswith("# "):
            body = f"# {title.strip()}\n\n{body}"
        raw = (body + "\n").encode("utf-8")
    else:  # txt
        body = strip_markdown_to_plain_text(markdown_content)
        if title.strip() and not body.startswith(title.strip()):
            body = f"{title.strip()}\n{'=' * min(40, len(title.strip()) * 2)}\n\n{body}"
        raw = (body + "\n").encode("utf-8")

    return filename, mime, raw


def format_session_as_markdown(
    session_title: str,
    messages: list[Any],
    compactions: list[Any] | None = None,
) -> str:
    parts = [f"# {session_title or '对话导出'}"]
    active_comps = [c for c in (compactions or []) if getattr(c, "status", "") == "active"]
    if active_comps:
        parts.append("## 阶段摘要概览")
        for idx, c in enumerate(active_comps, start=1):
            parts.append(f"### 摘要段 {idx}（覆盖 {c.covered_count} 条早期消息）\n{c.summary_text}")
    parts.append("## 完整原始对话记录")
    for idx, m in enumerate(messages, start=1):
        role_cn = "用户" if m.role == "user" else "助手"
        ts = (m.created_at or "")[:19].replace("T", " ")
        parts.append(f"### {idx}. {role_cn}（{ts}）\n\n{m.content.strip()}")
    return "\n\n".join(parts)


def format_notebook_as_markdown(
    notebook: Any,
    notes: list[Any],
    sources: list[Any] | None = None,
) -> str:
    parts = [f"# {notebook.title}"]
    if getattr(notebook, "description", ""):
        parts.append(notebook.description.strip())
    if notes:
        parts.append("## 笔记本笔记")
        for nt in notes:
            parts.append(f"### {nt.title}\n\n{nt.content.strip()}")
    if sources:
        parts.append("## 资料来源清单")
        for idx, s in enumerate(sources, start=1):
            parts.append(f"- **来源 {idx}**：{s.title}（{s.summary or f'{s.char_count} 字'}）")
    return "\n\n".join(parts)
