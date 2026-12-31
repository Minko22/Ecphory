"""Office document (Word/Excel/PowerPoint/PDF/CSV) and image parsing for Ecphory."""
from __future__ import annotations

import base64
import math
import posixpath
import csv
import io
import re
import struct
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile
from collections import OrderedDict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

MAX_DOCUMENT_BYTES = 20 * 1024 * 1024  # 20 MB for Office / PDF
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB for raster images
MAX_PLAIN_TEXT_BYTES = 2 * 1024 * 1024  # 2 MB for plain text / CSV / Markdown
MAX_ZIP_UNCOMPRESSED_BYTES = 32 * 1024 * 1024  # 32 MB zip-bomb ceiling
MAX_ZIP_MEMBER_BYTES = 16 * 1024 * 1024
MAX_ZIP_ENTRIES = 2000

MAX_EXTRACTED_CHARS = 80_000
MAX_EXCEL_ROWS_PER_SHEET = 300
MAX_EXCEL_COLS = 40
MAX_PDF_PAGES = 120
MAX_CSV_ROWS = 400
MAX_CSV_COLS = 40

OFFICE_EXTENSIONS: frozenset[str] = frozenset({".docx", ".xlsx", ".pptx", ".pdf"})
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
TABULAR_EXTENSIONS: frozenset[str] = frozenset({".csv", ".tsv"})
LEGACY_OFFICE_HINTS: dict[str, str] = {
    ".doc": ".docx",
    ".xls": ".xlsx 或 .csv",
    ".ppt": ".pptx",
}
TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt", ".md", ".markdown", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
        ".log", ".xml", ".html", ".htm", ".css", ".js", ".ts", ".jsx", ".tsx", ".py",
        ".sql", ".sh", ".bat", ".cmd", ".ps1", ".svg",
    }
)

IMAGE_MIME_TYPES: dict[str, str] = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "GIF": "image/gif",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
}

DOC_MIME_TYPES: dict[str, str] = {
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".pdf": "application/pdf",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
}

AttachmentKind = Literal["document", "image", "text"]


class ParsedDocument(BaseModel):
    filename: str
    ext: str
    kind: AttachmentKind
    mime_type: str
    size_bytes: int
    text: str = ""
    truncated: bool = False
    summary: str = ""
    warnings: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)
    image_base64: str | None = None

    def image_data_url(self) -> str | None:
        if self.kind != "image" or not self.image_base64:
            return None
        return f"data:{self.mime_type};base64,{self.image_base64}"


class StoredAttachment:
    """In-memory parsed attachment kept outside SQLite and user workspace."""

    __slots__ = ("id", "doc", "source", "workspace_rel_path", "raw_bytes", "created_at")

    def __init__(
        self,
        *,
        doc: ParsedDocument,
        source: Literal["upload", "workspace"] = "upload",
        workspace_rel_path: str | None = None,
        raw_bytes: bytes | None = None,
    ) -> None:
        self.id = f"att_{uuid.uuid4().hex[:10]}"
        self.doc = doc
        self.source = source
        self.workspace_rel_path = workspace_rel_path
        self.raw_bytes = raw_bytes
        self.created_at = time.time()

    def to_public_dict(
        self,
        *,
        include_text: bool = False,
        include_image_data_url: bool = False,
        preview_chars: int = 1200,
    ) -> dict[str, Any]:
        doc = self.doc
        out: dict[str, Any] = {
            "id": self.id,
            "name": doc.filename,
            "ext": doc.ext,
            "kind": doc.kind,
            "mime_type": doc.mime_type,
            "size_bytes": doc.size_bytes,
            "summary": doc.summary,
            "warnings": list(doc.warnings),
            "meta": dict(doc.meta),
            "truncated": doc.truncated,
            "source": self.source,
            "workspace_rel_path": self.workspace_rel_path,
        }
        if include_text:
            out["text"] = doc.text
        elif doc.text:
            out["preview_text"] = doc.text[:preview_chars]
        if include_image_data_url and doc.kind == "image":
            out["image_data_url"] = doc.image_data_url()
        return out

    def to_message_metadata(self, *, max_context_chars: int = 12_000) -> dict[str, Any]:
        """Compact metadata persisted on MessageRecord (never stores raw image base64)."""
        doc = self.doc
        entry: dict[str, Any] = {
            "id": self.id,
            "name": doc.filename,
            "ext": doc.ext,
            "kind": doc.kind,
            "mime_type": doc.mime_type,
            "size_bytes": doc.size_bytes,
            "summary": doc.summary,
            "warnings": list(doc.warnings),
            "meta": dict(doc.meta),
            "source": self.source,
            "workspace_rel_path": self.workspace_rel_path,
        }
        if doc.kind != "image" and doc.text:
            if len(doc.text) > max_context_chars:
                entry["context_text"] = doc.text[:max_context_chars] + "\n…（历史轮次仅保留前段内容）"
            else:
                entry["context_text"] = doc.text
        return entry


class AttachmentStore:
    """Bounded in-memory LRU cache of parsed attachments for the active server process."""

    def __init__(self, *, max_items: int = 64, max_total_bytes: int = 120 * 1024 * 1024) -> None:
        self.max_items = max_items
        self.max_total_bytes = max_total_bytes
        self._items: OrderedDict[str, StoredAttachment] = OrderedDict()

    def _approx_bytes(self, item: StoredAttachment) -> int:
        doc = item.doc
        return (
            len(doc.text.encode("utf-8", errors="ignore"))
            + (len(doc.image_base64 or "") if doc.image_base64 else 0)
            + (len(item.raw_bytes) if item.raw_bytes else 0)
        )

    def add(
        self,
        doc: ParsedDocument,
        *,
        source: Literal["upload", "workspace"] = "upload",
        workspace_rel_path: str | None = None,
        raw_bytes: bytes | None = None,
    ) -> StoredAttachment:
        rec = StoredAttachment(
            doc=doc,
            source=source,
            workspace_rel_path=workspace_rel_path,
            raw_bytes=raw_bytes,
        )
        self._items[rec.id] = rec
        self._items.move_to_end(rec.id)
        self._evict_if_needed()
        return rec

    def get(self, attachment_id: str) -> StoredAttachment | None:
        rec = self._items.get(attachment_id)
        if rec is not None:
            self._items.move_to_end(attachment_id)
        return rec

    def delete(self, attachment_id: str) -> bool:
        return self._items.pop(attachment_id, None) is not None

    def _evict_if_needed(self) -> None:
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)
        total = sum(self._approx_bytes(v) for v in self._items.values())
        while len(self._items) > 1 and total > self.max_total_bytes:
            _, dropped = self._items.popitem(last=False)
            total -= self._approx_bytes(dropped)


def is_office_document(path: Path | str) -> bool:
    return Path(path).suffix.lower() in OFFICE_EXTENSIONS


def is_image_file(path: Path | str) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def is_tabular_file(path: Path | str) -> bool:
    return Path(path).suffix.lower() in TABULAR_EXTENSIONS


def is_binary_non_patchable(path: Path | str) -> bool:
    ext = Path(path).suffix.lower()
    return ext in OFFICE_EXTENSIONS or ext in IMAGE_EXTENSIONS or ext in LEGACY_OFFICE_HINTS


def _format_size_kb(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{max(1, round(size_bytes / 1024))} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def _truncate_text(text: str, limit: int = MAX_EXTRACTED_CHARS) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[:limit].rstrip() + f"\n\n…（文档全文共 {len(text)} 字，已按上限截断至前 {limit} 字）", True


def _decode_text_bytes(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _clean_md_cell(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", (value or "").replace("\r", " ").replace("\n", " ")).strip()
    return cleaned.replace("|", "\\|")


def _render_markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    if width == 0:
        return ""
    normalized = [[_clean_md_cell(r[i] if i < len(r) else "") for i in range(width)] for r in rows]
    header = normalized[0]
    sep = ["---"] * width
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


# --- Safe ZIP / OOXML Helpers ---


def _open_safe_zip(data: bytes, label: str) -> zipfile.ZipFile:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data), "r")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"无法打开 {label} 文件：文件损坏或不是有效的压缩文档格式。") from exc

    infos = zf.infolist()
    if len(infos) > MAX_ZIP_ENTRIES:
        zf.close()
        raise ValueError(f"{label} 内部条目过多（>{MAX_ZIP_ENTRIES}），已拒绝解析以防资源耗尽。")

    total_uncompressed = 0
    for info in infos:
        name = info.filename.replace("\\", "/")
        if name.startswith("/") or ".." in Path(name).parts:
            zf.close()
            raise ValueError(f"{label} 包含不安全的内部路径，已拒绝解析。")
        total_uncompressed += max(0, info.file_size)
        if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
            zf.close()
            raise ValueError(f"{label} 解压后体积过大（>{MAX_ZIP_UNCOMPRESSED_BYTES // (1024 * 1024)} MB），已拒绝解析。")
    return zf


def _read_zip_member(zf: zipfile.ZipFile, name: str) -> bytes | None:
    try:
        info = zf.getinfo(name)
    except KeyError:
        return None
    if info.file_size > MAX_ZIP_MEMBER_BYTES:
        raise ValueError(f"文档内部节点 {name} 过大，已拒绝解析。")
    with zf.open(info, "r") as fp:
        raw = fp.read(MAX_ZIP_MEMBER_BYTES + 1)
    if len(raw) > MAX_ZIP_MEMBER_BYTES:
        raise ValueError(f"文档内部节点 {name} 实际解压体积超限，已拒绝解析。")
    return raw


def _read_zip_xml(zf: zipfile.ZipFile, name: str) -> ET.Element | None:
    raw = _read_zip_member(zf, name)
    if raw is None:
        return None
    try:
        return ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError(f"文档内部 XML ({name}) 解析失败：{exc}") from exc


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


# --- Word (.docx) Parser ---

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_W = f"{{{_W_NS}}}"


def _extract_docx_paragraph_text(p_el: ET.Element) -> str:
    parts: list[str] = []

    def _walk(node: ET.Element) -> None:
        tag = _local_tag(node.tag)
        # Skip tracked deletions and non-content property elements.
        if tag in ("del", "pPr", "rPr", "fldChar", "instrText", "proofErr", "bookmarkStart", "bookmarkEnd"):
            return
        if tag == "t" and node.text:
            parts.append(node.text)
            return
        if tag == "tab":
            parts.append("\t")
            return
        if tag in ("br", "cr"):
            parts.append("\n")
            return
        for child in node:
            _walk(child)

    _walk(p_el)
    return "".join(parts).strip()


def _detect_docx_heading_level(p_el: ET.Element) -> int:
    ppr = p_el.find(f"{_W}pPr")
    if ppr is None:
        return 0
    pstyle = ppr.find(f"{_W}pStyle")
    if pstyle is not None:
        val = (pstyle.attrib.get(f"{_W}val") or pstyle.attrib.get("val") or "").strip()
        low = val.lower()
        if low in ("title", "标题"):
            return 1
        m = re.match(r"^(?:heading|标题)\s*([1-6])$", low)
        if m:
            return min(4, int(m.group(1)))
        if val in ("1", "2", "3", "4"):
            return int(val)
    outline = ppr.find(f"{_W}outlineLvl")
    if outline is not None:
        val = outline.attrib.get(f"{_W}val") or outline.attrib.get("val")
        if val is not None and val.isdigit():
            lvl = int(val) + 1
            if 1 <= lvl <= 4:
                return lvl
    return 0


def _is_docx_list_item(p_el: ET.Element) -> bool:
    ppr = p_el.find(f"{_W}pPr")
    return ppr is not None and ppr.find(f"{_W}numPr") is not None


def _extract_docx_table(tbl_el: ET.Element) -> list[list[str]]:
    rows: list[list[str]] = []
    for tr in tbl_el.findall(f"{_W}tr"):
        row_cells: list[str] = []
        for tc in tr.findall(f"{_W}tc"):
            cell_paras = [
                _extract_docx_paragraph_text(p)
                for p in tc.findall(f"{_W}p")
            ]
            cell_text = " / ".join(t for t in cell_paras if t)
            row_cells.append(cell_text)
        if any(c.strip() for c in row_cells):
            rows.append(row_cells)
    return rows


def parse_docx(data: bytes, filename: str) -> ParsedDocument:
    with _open_safe_zip(data, "Word (.docx)") as zf:
        doc_xml = _read_zip_xml(zf, "word/document.xml")
        if doc_xml is None:
            raise ValueError("该 .docx 文件缺少正文结构（word/document.xml），可能不是有效的 Word 文档。")

        body = doc_xml.find(f"{_W}body")
        if body is None:
            raise ValueError("该 .docx 文件缺少正文节点。")

        blocks: list[str] = []
        para_count = 0
        table_count = 0

        for child in body:
            tag = _local_tag(child.tag)
            if tag == "p":
                txt = _extract_docx_paragraph_text(child)
                if not txt:
                    continue
                para_count += 1
                lvl = _detect_docx_heading_level(child)
                if lvl > 0:
                    blocks.append(f"{'#' * lvl} {txt}")
                elif _is_docx_list_item(child):
                    blocks.append(f"- {txt}")
                else:
                    blocks.append(txt)
            elif tag == "tbl":
                table_rows = _extract_docx_table(child)
                if table_rows:
                    table_count += 1
                    blocks.append(_render_markdown_table(table_rows))

        # Footnotes (skip built-in separator / continuationSeparator)
        footnotes_xml = _read_zip_xml(zf, "word/footnotes.xml")
        footnote_lines: list[str] = []
        if footnotes_xml is not None:
            for fn in footnotes_xml.findall(f"{_W}footnote"):
                ftype = fn.attrib.get(f"{_W}type") or fn.attrib.get("type") or ""
                if ftype in ("separator", "continuationSeparator"):
                    continue
                fn_id = fn.attrib.get(f"{_W}id") or fn.attrib.get("id") or ""
                fn_text = " ".join(
                    t for t in (_extract_docx_paragraph_text(p) for p in fn.findall(f"{_W}p")) if t
                ).strip()
                if fn_text:
                    footnote_lines.append(f"- [{fn_id}] {fn_text}")
        if footnote_lines:
            blocks.append("## 脚注\n" + "\n".join(footnote_lines))

        # Comments
        comments_xml = _read_zip_xml(zf, "word/comments.xml")
        comment_lines: list[str] = []
        if comments_xml is not None:
            for cm in comments_xml.findall(f"{_W}comment"):
                author = cm.attrib.get(f"{_W}author") or cm.attrib.get("author") or "批注"
                cm_text = " ".join(
                    t for t in (_extract_docx_paragraph_text(p) for p in cm.findall(f"{_W}p")) if t
                ).strip()
                if cm_text:
                    comment_lines.append(f"- {author}：{cm_text}")
        if comment_lines:
            blocks.append("## 批注\n" + "\n".join(comment_lines))

        media_files = [
            n for n in zf.namelist()
            if n.startswith("word/media/") and not n.endswith("/")
        ]

    raw_text = "\n\n".join(blocks).strip()
    text, truncated = _truncate_text(raw_text)
    warnings: list[str] = []
    if media_files:
        warnings.append(f"文档内含 {len(media_files)} 张内嵌图片，当前仅提取文字与表格；如需识别图中内容可截图后粘贴。")
    if not text:
        warnings.append("未能从该 Word 文档中提取到正文文字，可能全为图片或空白文档。")
    if truncated:
        warnings.append(f"文档内容较长，仅保留前 {MAX_EXTRACTED_CHARS} 字。")

    parts = [f"Word · {para_count} 段"]
    if table_count:
        parts.append(f"{table_count} 个表格")
    if media_files:
        parts.append(f"{len(media_files)} 张内嵌图")
    parts.append(_format_size_kb(len(data)))

    return ParsedDocument(
        filename=filename,
        ext=".docx",
        kind="document",
        mime_type=DOC_MIME_TYPES[".docx"],
        size_bytes=len(data),
        text=text,
        truncated=truncated,
        summary=" · ".join(parts),
        warnings=warnings,
        meta={
            "paragraphs": para_count,
            "tables": table_count,
            "footnotes": len(footnote_lines),
            "comments": len(comment_lines),
            "embedded_images": len(media_files),
            "char_count": len(raw_text),
        },
    )


# --- Excel (.xlsx) Parser ---

_CELL_REF_RE = re.compile(r"^([A-Za-z]+)(\d+)$")
_BUILTIN_DATE_FMT_IDS = (
    set(range(14, 23))
    | set(range(27, 37))
    | {45, 46, 47}
    | set(range(50, 59))
)


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def _is_date_format_code(code: str) -> bool:
    # Strip quoted literals and bracketed color/locale tags like [Red] or [$-409].
    cleaned = re.sub(r'"[^"]*"', "", code)
    cleaned = re.sub(r"\[[^\]]*\]", "", cleaned)
    cleaned = re.sub(r"\\.", "", cleaned).lower()
    return any(tok in cleaned for tok in ("yy", "mm", "dd", "hh", "ss", "年", "月", "日"))


def _excel_serial_to_str(serial: float, *, date1904: bool = False) -> str:
    if serial < 0 or serial > 2_958_465:  # beyond year 9999
        return str(serial)
    if date1904:
        base = datetime(1904, 1, 1)
        dt = base + timedelta(days=serial)
    else:
        # Excel 1900 system mistakenly treats 1900-02-29 as serial 60.
        base = datetime(1899, 12, 31)
        adjusted = serial - 1 if serial >= 60 else serial
        dt = base + timedelta(days=adjusted)
    if abs(serial - round(serial)) < 1e-6:
        return dt.strftime("%Y-%m-%d")
    if serial < 1.0:
        return dt.strftime("%H:%M:%S")
    return dt.strftime("%Y-%m-%d %H:%M")


def _format_excel_number(raw: str, *, fmt: str, date1904: bool) -> str:
    try:
        val = float(raw)
    except ValueError:
        return raw
    if not math.isfinite(val):
        return raw
    if fmt.endswith("%"):
        decimals = len(fmt.partition(".")[2].rstrip("%"))
        return f"{val:.{decimals}%}"
    if fmt.startswith("["):
        # Elapsed time is measured in days and must not wrap after 24 hours.
        if abs(val) > 1e12:
            return raw
        seconds = round(abs(val) * 86400)
        unit = {"h": 3600, "m": 60, "s": 1}[fmt[1]]
        result = ("-" if val < 0 else "") + str(seconds // unit)
        if ":mm" in fmt:
            result += f":{seconds // 60 % 60:02d}"
        if ":ss" in fmt:
            result += f":{seconds % 60:02d}"
        return result
    if fmt == "date":
        return _excel_serial_to_str(val, date1904=date1904)
    if val.is_integer() and abs(val) < 1e15:
        return str(int(val))
    return f"{val:.10g}"


def _load_xlsx_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    root = _read_zip_xml(zf, "xl/sharedStrings.xml")
    if root is None:
        return []
    strings: list[str] = []
    for si in root:
        if _local_tag(si.tag) != "si":
            continue
        chunks: list[str] = []
        for elem in si.iter():
            if _local_tag(elem.tag) == "t" and elem.text:
                chunks.append(elem.text)
        strings.append("".join(chunks))
    return strings


def _load_xlsx_formats(zf: zipfile.ZipFile) -> dict[int, str]:
    root = _read_zip_xml(zf, "xl/styles.xml")
    if root is None:
        return {}
    formats = {fid: "date" for fid in _BUILTIN_DATE_FMT_IDS}
    formats.update({9: "0%", 10: "0.00%", 46: "[h]:mm:ss"})
    for item in root.iter():
        fid = item.get("numFmtId", "")
        if _local_tag(item.tag) == "numFmt" and fid.isdigit():
            code = item.get("formatCode", "").split(";")[0].strip().lower()
            if re.fullmatch(r"\[(?:h+|m+|s+)\](?::mm)?(?::ss)?|0(?:\.0{1,10})?%", code):
                formats[int(fid)] = code
            elif _is_date_format_code(code):
                formats[int(fid)] = "date"
    for group in root:
        if _local_tag(group.tag) == "cellXfs":
            styles = (c for c in group if _local_tag(c.tag) == "xf")
            return {i: formats.get(int(c.get("numFmtId", "0")), "")
                    for i, c in enumerate(styles) if c.get("numFmtId", "0").isdigit()}
    return {}


def _resolve_xlsx_sheets(zf: zipfile.ZipFile) -> tuple[list[tuple[str, str]], bool]:
    wb_xml = _read_zip_xml(zf, "xl/workbook.xml")
    if wb_xml is None:
        raise ValueError("该 .xlsx 文件缺少工作簿结构（xl/workbook.xml），可能不是有效的 Excel 文档。")

    date1904 = False
    for elem in wb_xml.iter():
        if _local_tag(elem.tag) == "workbookPr":
            if elem.attrib.get("date1904") in ("1", "true", "TRUE"):
                date1904 = True
            break

    rels_map: dict[str, str] = {}
    rels_xml = _read_zip_xml(zf, "xl/_rels/workbook.xml.rels")
    if rels_xml is not None:
        for rel in rels_xml:
            if _local_tag(rel.tag) != "Relationship":
                continue
            rid = rel.attrib.get("Id")
            target = rel.attrib.get("Target")
            if rid and target:
                norm = target.replace("\\", "/").lstrip("/")
                if not norm.startswith("xl/"):
                    norm = f"xl/{norm}"
                rels_map[rid] = norm

    sheets: list[tuple[str, str]] = []
    for elem in wb_xml.iter():
        if _local_tag(elem.tag) != "sheet":
            continue
        name = elem.attrib.get("name") or f"Sheet{len(sheets) + 1}"
        rid = ""
        for k, v in elem.attrib.items():
            if _local_tag(k) == "id":
                rid = v
                break
        target = rels_map.get(rid) or f"xl/worksheets/sheet{len(sheets) + 1}.xml"
        sheets.append((name, target))
    return sheets, date1904


def parse_xlsx(data: bytes, filename: str) -> ParsedDocument:
    with _open_safe_zip(data, "Excel (.xlsx)") as zf:
        sheets_meta, date1904 = _resolve_xlsx_sheets(zf)
        shared_strings = _load_xlsx_shared_strings(zf)
        formats = _load_xlsx_formats(zf)

        sections: list[str] = []
        warnings: list[str] = []
        sheet_summaries: list[dict[str, Any]] = []
        total_rows = 0

        for sheet_name, target in sheets_meta:
            sheet_xml = _read_zip_xml(zf, target)
            if sheet_xml is None:
                continue
            sheet_data = None
            for child in sheet_xml:
                if _local_tag(child.tag) == "sheetData":
                    sheet_data = child
                    break
            if sheet_data is None:
                continue

            parsed_rows: list[list[str]] = []
            actual_row_count = 0
            max_col_seen = 0
            rows_truncated = False
            cols_truncated = False

            for row_el in sheet_data:
                if _local_tag(row_el.tag) != "row":
                    continue
                row_values: dict[int, str] = {}
                seq_col = 0
                for c_el in row_el:
                    if _local_tag(c_el.tag) != "c":
                        continue
                    ref = c_el.attrib.get("r", "")
                    m = _CELL_REF_RE.match(ref)
                    col_idx = _col_letters_to_index(m.group(1)) if m else seq_col
                    seq_col = col_idx + 1

                    if col_idx >= MAX_EXCEL_COLS:
                        cols_truncated = True
                        continue

                    ctype = c_el.attrib.get("t", "")
                    style_str = c_el.attrib.get("s", "")
                    fmt = formats.get(int(style_str or "0"), "") if not style_str or style_str.isdigit() else ""

                    val_text = ""
                    if ctype == "inlineStr":
                        chunks = [e.text for e in c_el.iter() if _local_tag(e.tag) == "t" and e.text]
                        val_text = "".join(chunks)
                    else:
                        v_el = next((ch for ch in c_el if _local_tag(ch.tag) == "v"), None)
                        raw_v = v_el.text if (v_el is not None and v_el.text is not None) else ""
                        if ctype == "s":
                            if raw_v.isdigit():
                                sidx = int(raw_v)
                                val_text = shared_strings[sidx] if 0 <= sidx < len(shared_strings) else ""
                        elif ctype == "b":
                            val_text = "TRUE" if raw_v == "1" else "FALSE"
                        elif ctype in ("str", "e"):
                            val_text = raw_v
                        elif raw_v != "":
                            val_text = _format_excel_number(raw_v, fmt=fmt, date1904=date1904)

                    if val_text != "":
                        row_values[col_idx] = val_text
                        max_col_seen = max(max_col_seen, col_idx + 1)

                if not row_values:
                    continue
                actual_row_count += 1
                if len(parsed_rows) < MAX_EXCEL_ROWS_PER_SHEET:
                    width = max(row_values) + 1
                    parsed_rows.append([row_values.get(i, "") for i in range(width)])
                else:
                    rows_truncated = True

            total_rows += actual_row_count
            sheet_summaries.append(
                {"name": sheet_name, "rows": actual_row_count, "cols": max_col_seen}
            )
            if not parsed_rows:
                sections.append(f"## 工作表：{sheet_name}（空表）")
                continue

            header_line = f"## 工作表：{sheet_name}（共 {actual_row_count} 行 × {max_col_seen} 列）"
            body_md = _render_markdown_table(parsed_rows)
            notes: list[str] = []
            if rows_truncated:
                notes.append(f"仅展示前 {MAX_EXCEL_ROWS_PER_SHEET} 行，其余 {actual_row_count - MAX_EXCEL_ROWS_PER_SHEET} 行已省略")
            if cols_truncated:
                notes.append(f"列数超过 {MAX_EXCEL_COLS} 列，右侧超出部分已省略")
            if notes:
                note_text = "；".join(notes)
                warnings.append(f"工作表「{sheet_name}」：{note_text}。")
                sections.append(f"{header_line}\n\n{body_md}\n\n> 注：{note_text}")
            else:
                sections.append(f"{header_line}\n\n{body_md}")

    raw_text = "\n\n".join(sections).strip()
    text, truncated = _truncate_text(raw_text)
    if truncated:
        warnings.append(f"表格内容较长，仅保留前 {MAX_EXTRACTED_CHARS} 字。")
    if not sheet_summaries:
        warnings.append("未能从该 Excel 文件中读取到有效工作表。")

    summary = f"Excel · {len(sheet_summaries)} 个工作表 · 共 {total_rows} 行 · {_format_size_kb(len(data))}"
    return ParsedDocument(
        filename=filename,
        ext=".xlsx",
        kind="document",
        mime_type=DOC_MIME_TYPES[".xlsx"],
        size_bytes=len(data),
        text=text,
        truncated=truncated,
        summary=summary,
        warnings=warnings,
        meta={
            "sheets": sheet_summaries,
            "sheet_count": len(sheet_summaries),
            "total_rows": total_rows,
            "char_count": len(raw_text),
        },
    )


# --- PowerPoint (.pptx) Parser ---

_SLIDE_RE = re.compile(r"^ppt/slides/slide(\d+)\.xml$")


def _extract_drawingml_blocks(root: ET.Element) -> list[str]:
    blocks: list[str] = []
    # Extract tables first or inline by walking graphic frames and text bodies.
    for elem in root.iter():
        tag = _local_tag(elem.tag)
        if tag == "txBody":
            lines: list[str] = []
            for p in elem:
                if _local_tag(p.tag) != "p":
                    continue
                t_parts = [ch.text for ch in p.iter() if _local_tag(ch.tag) == "t" and ch.text]
                line = "".join(t_parts).strip()
                if line:
                    lines.append(line)
            if lines:
                blocks.append("\n".join(lines))
        elif tag == "tbl":
            rows: list[list[str]] = []
            for tr in elem:
                if _local_tag(tr.tag) != "tr":
                    continue
                row_cells: list[str] = []
                for tc in tr:
                    if _local_tag(tc.tag) != "tc":
                        continue
                    t_parts = [ch.text for ch in tc.iter() if _local_tag(ch.tag) == "t" and ch.text]
                    row_cells.append(" ".join("".join(t_parts).split()))
                if any(row_cells):
                    rows.append(row_cells)
            if rows:
                blocks.append(_render_markdown_table(rows))
    return blocks


def _ppt_relationships(zf: zipfile.ZipFile, part: str, kind: str) -> dict[str, str]:
    folder, name = posixpath.split(part)
    rels = _read_zip_xml(zf, f"{folder}/_rels/{name}.rels")
    if rels is None:
        return {}
    result = {}
    for rel in rels:
        if rel.get("TargetMode") == "External" or not rel.get("Type", "").endswith("/" + kind):
            continue
        target = posixpath.normpath(posixpath.join(folder, rel.get("Target", ""))).lstrip("/")
        if target.startswith("ppt/") and target in zf.NameToInfo:
            result[rel.get("Id", "")] = target
    return result


def parse_pptx(data: bytes, filename: str) -> ParsedDocument:
    with _open_safe_zip(data, "PowerPoint (.pptx)") as zf:
        presentation = _read_zip_xml(zf, "ppt/presentation.xml")
        order = presentation.find("{*}sldIdLst") if presentation is not None else None
        slide_entries: list[tuple[int, str]] = []
        if order is not None:
            targets = _ppt_relationships(zf, "ppt/presentation.xml", "slide")
            for slide in order.findall("{*}sldId"):
                rid = next((v for k, v in slide.attrib.items() if k.endswith("}id")), "")
                if rid not in targets:
                    raise ValueError("幻灯片顺序信息不完整，请重新导出 PPT。")
                slide_entries.append((len(slide_entries) + 1, targets[rid]))
        else:
            # Minimal exporters sometimes omit the presentation manifest.
            slide_entries = sorted((int(m.group(1)), name) for name in zf.namelist()
                                   if (m := _SLIDE_RE.match(name)))

        if not slide_entries:
            raise ValueError("该 .pptx 文件中未找到幻灯片页面。")

        sections: list[str] = []
        for idx, slide_path in slide_entries:
            slide_xml = _read_zip_xml(zf, slide_path)
            if slide_xml is None:
                continue
            slide_blocks = _extract_drawingml_blocks(slide_xml)
            notes = _ppt_relationships(zf, slide_path, "notesSlide")
            fallback = f"ppt/notesSlides/notesSlide{idx}.xml" if order is None else None
            note_path = next(iter(notes.values()), fallback)
            note_xml = _read_zip_xml(zf, note_path) if note_path else None
            note_lines: list[str] = []
            if note_xml is not None:
                for b in _extract_drawingml_blocks(note_xml):
                    if b.strip() and not b.strip().isdigit():
                        note_lines.append(b.strip())
            body = "\n\n".join(slide_blocks) if slide_blocks else "（本页无文本内容）"
            if note_lines:
                body += "\n\n> 演讲者备注：" + " ".join(note_lines)
            sections.append(f"## 第 {idx} 页\n\n{body}")

        media_files = [n for n in zf.namelist() if n.startswith("ppt/media/") and not n.endswith("/")]

    raw_text = "\n\n".join(sections).strip()
    text, truncated = _truncate_text(raw_text)
    warnings: list[str] = []
    if media_files:
        warnings.append(f"演示文稿内含 {len(media_files)} 个图片/媒体文件，当前仅提取文字、表格与备注。")
    if truncated:
        warnings.append(f"演示文稿内容较长，仅保留前 {MAX_EXTRACTED_CHARS} 字。")

    summary = f"PPT · {len(slide_entries)} 页 · {_format_size_kb(len(data))}"
    return ParsedDocument(
        filename=filename,
        ext=".pptx",
        kind="document",
        mime_type=DOC_MIME_TYPES[".pptx"],
        size_bytes=len(data),
        text=text,
        truncated=truncated,
        summary=summary,
        warnings=warnings,
        meta={
            "slides": len(slide_entries),
            "embedded_images": len(media_files),
            "char_count": len(raw_text),
        },
    )


# --- PDF (.pdf) Parser ---


def parse_pdf(data: bytes, filename: str) -> ParsedDocument:
    if not data.lstrip().startswith(b"%PDF-"):
        raise ValueError("该文件不是有效的 PDF 文档（缺少 %PDF 文件头）。")
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError(
            "当前运行环境尚未安装 PDF 解析组件 pypdf，请在仓库目录执行 pip install -r requirements.txt 后重试。"
        ) from exc

    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise ValueError(f"PDF 文件解析失败（可能损坏或格式不受支持）：{exc}") from exc

    if reader.is_encrypted:
        try:
            res = reader.decrypt("")
            if not res:
                raise ValueError("该 PDF 已加密受密码保护，请先解除密码后再拖入。")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("该 PDF 已加密受密码保护，请先解除密码后再拖入。") from exc

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError("该 PDF 不包含任何页面。")

    pages_to_read = min(total_pages, MAX_PDF_PAGES)
    sections: list[str] = []
    non_ws_chars = 0

    for idx in range(pages_to_read):
        try:
            page_text = (reader.pages[idx].extract_text() or "").replace("\x00", "").strip()
        except Exception:
            page_text = ""
        non_ws_chars += len(re.sub(r"\s+", "", page_text))
        if page_text:
            sections.append(f"## 第 {idx + 1} 页\n\n{page_text}")
        else:
            sections.append(f"## 第 {idx + 1} 页\n\n（本页未检测到可选中文字）")

    raw_text = "\n\n".join(sections).strip()
    text, truncated = _truncate_text(raw_text)
    warnings: list[str] = []

    scanned_likely = total_pages > 0 and non_ws_chars < max(20, pages_to_read * 10)
    if scanned_likely:
        warnings.append(
            "此 PDF 提取到的可选中文字极少，很可能是扫描图片版；建议截图或导出页面图片后配合支持视觉的本机模型识别。"
        )
    if total_pages > MAX_PDF_PAGES:
        warnings.append(f"PDF 共 {total_pages} 页，仅解析前 {MAX_PDF_PAGES} 页。")
    if truncated:
        warnings.append(f"PDF 文本较长，仅保留前 {MAX_EXTRACTED_CHARS} 字。")

    summary = f"PDF · {total_pages} 页 · {_format_size_kb(len(data))}"
    if scanned_likely:
        summary += " · 疑似扫描件"

    return ParsedDocument(
        filename=filename,
        ext=".pdf",
        kind="document",
        mime_type=DOC_MIME_TYPES[".pdf"],
        size_bytes=len(data),
        text=text,
        truncated=truncated or (total_pages > MAX_PDF_PAGES),
        summary=summary,
        warnings=warnings,
        meta={
            "pages": total_pages,
            "parsed_pages": pages_to_read,
            "scanned_likely": scanned_likely,
            "char_count": non_ws_chars,
        },
    )


# --- CSV / TSV Parser ---


def parse_tabular_text(data: bytes, filename: str, *, delimiter: str = ",") -> ParsedDocument:
    decoded = _decode_text_bytes(data)
    reader = csv.reader(io.StringIO(decoded), delimiter=delimiter)
    rows: list[list[str]] = []
    total_rows = 0
    max_cols = 0
    rows_truncated = False
    cols_truncated = False

    for raw_row in reader:
        if not any(cell.strip() for cell in raw_row):
            continue
        total_rows += 1
        if len(raw_row) > MAX_CSV_COLS:
            cols_truncated = True
            raw_row = raw_row[:MAX_CSV_COLS]
        max_cols = max(max_cols, len(raw_row))
        if len(rows) < MAX_CSV_ROWS:
            rows.append(raw_row)
        else:
            rows_truncated = True

    md = _render_markdown_table(rows) if rows else decoded.strip()
    text, truncated = _truncate_text(md)
    warnings: list[str] = []
    if rows_truncated:
        warnings.append(f"表格共 {total_rows} 行，仅展示前 {MAX_CSV_ROWS} 行。")
    if cols_truncated:
        warnings.append(f"表格列数超过 {MAX_CSV_COLS} 列，右侧超出部分已省略。")
    if truncated:
        warnings.append(f"表格文本较长，仅保留前 {MAX_EXTRACTED_CHARS} 字。")

    ext = Path(filename).suffix.lower() or (".tsv" if delimiter == "\t" else ".csv")
    label = "TSV" if delimiter == "\t" else "CSV"
    return ParsedDocument(
        filename=filename,
        ext=ext,
        kind="document",
        mime_type=DOC_MIME_TYPES.get(ext, "text/csv"),
        size_bytes=len(data),
        text=text,
        truncated=truncated or rows_truncated or cols_truncated,
        summary=f"{label} · {total_rows} 行 × {max_cols} 列 · {_format_size_kb(len(data))}",
        warnings=warnings,
        meta={"total_rows": total_rows, "cols": max_cols, "char_count": len(md)},
    )


# --- Pure-Python Raster Image Header Inspector ---


def _inspect_image_header(data: bytes) -> tuple[str, int, int]:
    """Validate actual image magic bytes and return (format_name, width, height)."""
    if len(data) < 12:
        raise ValueError("图片文件过小或已损坏。")

    # PNG
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24 and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        return "PNG", w, h

    # GIF
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        w, h = struct.unpack("<HH", data[6:10])
        return "GIF", w, h

    # BMP
    if data[:2] == b"BM" and len(data) >= 26:
        w, h = struct.unpack("<ii", data[18:26])
        return "BMP", abs(w), abs(h)

    # WEBP (RIFF....WEBP)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        chunk = data[12:16]
        if chunk == b"VP8X" and len(data) >= 30:
            w = 1 + int.from_bytes(data[24:27], "little")
            h = 1 + int.from_bytes(data[27:30], "little")
            return "WEBP", w, h
        if chunk == b"VP8L" and len(data) >= 25:
            bits = struct.unpack("<I", data[21:25])[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return "WEBP", w, h
        if chunk == b"VP8 " and len(data) >= 30 and data[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack("<HH", data[26:30])
            return "WEBP", w & 0x3FFF, h & 0x3FFF
        return "WEBP", 0, 0

    # JPEG
    if data[:2] == b"\xff\xd8":
        i = 2
        n = len(data)
        while i + 4 < n:
            if data[i] != 0xFF:
                i += 1
                continue
            while i < n and data[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", data[i : i + 2])[0]
            if seg_len < 2:
                break
            # SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if i + 7 <= n:
                    h, w = struct.unpack(">HH", data[i + 3 : i + 7])
                    return "JPEG", w, h
            i += seg_len
        return "JPEG", 0, 0

    raise ValueError("图片格式不受支持或文件头已损坏（支持 PNG / JPG / WEBP / GIF / BMP）。")


def parse_image(data: bytes, filename: str) -> ParsedDocument:
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"图片体积超过限制（最大 {MAX_IMAGE_BYTES // (1024 * 1024)} MB）。")
    fmt, width, height = _inspect_image_header(data)
    mime = IMAGE_MIME_TYPES[fmt]
    b64 = base64.b64encode(data).decode("ascii")
    dim_str = f"{width}×{height}" if width > 0 and height > 0 else "尺寸未知"
    ext = Path(filename).suffix.lower() or f".{fmt.lower()}"
    return ParsedDocument(
        filename=filename,
        ext=ext,
        kind="image",
        mime_type=mime,
        size_bytes=len(data),
        text="",
        truncated=False,
        summary=f"{fmt} 图片 · {dim_str} · {_format_size_kb(len(data))}",
        warnings=[],
        meta={
            "image_format": fmt,
            "width": width,
            "height": height,
        },
        image_base64=b64,
    )


# --- Plain Text Fallback ---


def parse_plain_text(data: bytes, filename: str) -> ParsedDocument:
    if len(data) > MAX_PLAIN_TEXT_BYTES:
        raise ValueError(f"文本文件过大（最大 {MAX_PLAIN_TEXT_BYTES // (1024 * 1024)} MB）。")
    if b"\x00" in data[:8192]:
        raise ValueError(f"文件「{filename}」似乎是二进制文件，暂不支持直接解析。")
    raw_text = _decode_text_bytes(data)
    text, truncated = _truncate_text(raw_text)
    line_count = len(raw_text.splitlines())
    ext = Path(filename).suffix.lower() or ".txt"
    warnings = [f"文本较长，仅保留前 {MAX_EXTRACTED_CHARS} 字。"] if truncated else []
    return ParsedDocument(
        filename=filename,
        ext=ext,
        kind="text",
        mime_type="text/markdown" if ext in (".md", ".markdown") else "text/plain",
        size_bytes=len(data),
        text=text,
        truncated=truncated,
        summary=f"文本 · {line_count} 行 · {_format_size_kb(len(data))}",
        warnings=warnings,
        meta={"lines": line_count, "char_count": len(raw_text)},
    )


# --- Unified Entry Points ---


def sanitize_filename(filename: str) -> str:
    clean = Path((filename or "").replace("\\", "/")).name.strip()
    return clean[:180] or "未命名文件"


def parse_bytes(data: bytes, filename: str) -> ParsedDocument:
    clean_name = sanitize_filename(filename)
    if not data:
        raise ValueError(f"文件「{clean_name}」为空，无法解析。")

    ext = Path(clean_name).suffix.lower()
    if ext in LEGACY_OFFICE_HINTS:
        raise ValueError(
            f"暂不支持旧版二进制 {ext} 格式，请在 Word/Excel/WPS 中另存为 {LEGACY_OFFICE_HINTS[ext]} 后再试。"
        )

    if ext in IMAGE_EXTENSIONS:
        return parse_image(data, clean_name)

    if ext in OFFICE_EXTENSIONS:
        if len(data) > MAX_DOCUMENT_BYTES:
            raise ValueError(f"文档体积超过限制（最大 {MAX_DOCUMENT_BYTES // (1024 * 1024)} MB）。")
        if ext == ".docx":
            return parse_docx(data, clean_name)
        if ext == ".xlsx":
            return parse_xlsx(data, clean_name)
        if ext == ".pptx":
            return parse_pptx(data, clean_name)
        if ext == ".pdf":
            return parse_pdf(data, clean_name)

    if ext == ".csv":
        if len(data) > MAX_PLAIN_TEXT_BYTES:
            raise ValueError(f"表格文件过大（最大 {MAX_PLAIN_TEXT_BYTES // (1024 * 1024)} MB）。")
        return parse_tabular_text(data, clean_name, delimiter=",")

    if ext == ".tsv":
        if len(data) > MAX_PLAIN_TEXT_BYTES:
            raise ValueError(f"表格文件过大（最大 {MAX_PLAIN_TEXT_BYTES // (1024 * 1024)} MB）。")
        return parse_tabular_text(data, clean_name, delimiter="\t")

    if ext in TEXT_EXTENSIONS or ext == "":
        return parse_plain_text(data, clean_name)

    # Sniff common raster images even if extension was missing/unusual.
    try:
        _inspect_image_header(data)
        return parse_image(data, clean_name)
    except ValueError:
        pass

    raise ValueError(
        f"暂不支持「{ext}」格式。目前支持 Word (.docx)、Excel (.xlsx)、PPT (.pptx)、PDF (.pdf)、"
        "图片 (PNG/JPG/WEBP/GIF/BMP) 以及 CSV/Markdown/纯文本文件。"
    )


def parse_file_path(path: Path) -> ParsedDocument:
    target = Path(path)
    if not target.exists() or not target.is_file():
        raise ValueError(f"文件不存在：{target.name}")
    ext = target.suffix.lower()
    max_allowed = (
        MAX_IMAGE_BYTES
        if ext in IMAGE_EXTENSIONS
        else (MAX_DOCUMENT_BYTES if ext in OFFICE_EXTENSIONS else MAX_PLAIN_TEXT_BYTES)
    )
    size = target.stat().st_size
    if size > max_allowed:
        raise ValueError(f"文件「{target.name}」过大（{_format_size_kb(size)}），超过上限 {_format_size_kb(max_allowed)}。")
    return parse_bytes(target.read_bytes(), target.name)
