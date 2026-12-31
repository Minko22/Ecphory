from __future__ import annotations

import base64
import io
import json
import os
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from apps.assistant.api import app
from christmas_eve.documents import (
    MAX_ZIP_UNCOMPRESSED_BYTES,
    parse_bytes,
)
from christmas_eve.harness import AgentHarness, HarnessRequest
from christmas_eve.ollama import MOCK_MODEL_ID, MockModel, Ollama
from christmas_eve.storage import Storage
from christmas_eve.tools import create_default_registry


# --- Synthetic Office & Media Fixture Builders (Zero External Fixture Files) ---


def _make_docx_bytes(
    *,
    heading: str = "项目周报",
    paragraphs: tuple[str, ...] = ("第一段：本周完成预算初审。",),
    deleted_text: str = "已删除的旧条款",
    table_rows: list[list[str]] | None = None,
    footnote: str = "注：数据截至周五。",
    comment: tuple[str, str] | None = ("张明", "请核对总额"),
    with_media: bool = False,
) -> bytes:
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body_parts = [
        f'<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>{heading}</w:t></w:r></w:p>'
    ]
    for p in paragraphs:
        body_parts.append(
            f"<w:p><w:r><w:t>{p}</w:t></w:r>"
            f"<w:del><w:r><w:delText>{deleted_text}</w:delText><w:t>{deleted_text}</w:t></w:r></w:del></w:p>"
        )
    if table_rows:
        tr_xml = []
        for row in table_rows:
            tc_xml = "".join(f"<w:tc><w:p><w:r><w:t>{cell}</w:t></w:r></w:p></w:tc>" for cell in row)
            tr_xml.append(f"<w:tr>{tc_xml}</w:tr>")
        body_parts.append(f"<w:tbl>{''.join(tr_xml)}</w:tbl>")

    doc_xml = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{w_ns}"><w:body>{"".join(body_parts)}</w:body></w:document>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", doc_xml.encode("utf-8"))
        if footnote:
            fn_xml = (
                f'<?xml version="1.0" encoding="UTF-8"?>'
                f'<w:footnotes xmlns:w="{w_ns}">'
                f'<w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:t>---</w:t></w:r></w:p></w:footnote>'
                f'<w:footnote w:id="1"><w:p><w:r><w:t>{footnote}</w:t></w:r></w:p></w:footnote>'
                f"</w:footnotes>"
            )
            zf.writestr("word/footnotes.xml", fn_xml.encode("utf-8"))
        if comment:
            author, text = comment
            cm_xml = (
                f'<?xml version="1.0" encoding="UTF-8"?>'
                f'<w:comments xmlns:w="{w_ns}">'
                f'<w:comment w:id="0" w:author="{author}"><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:comment>'
                f"</w:comments>"
            )
            zf.writestr("word/comments.xml", cm_xml.encode("utf-8"))
        if with_media:
            zf.writestr("word/media/image1.png", _make_png_bytes(16, 16))
    return buf.getvalue()


def _make_xlsx_bytes(*, date1904: bool = False) -> bytes:
    main_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    r_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg_rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"

    wb_pr = '<workbookPr date1904="1"/>' if date1904 else '<workbookPr date1904="0"/>'
    workbook_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<workbook xmlns="{main_ns}" xmlns:r="{r_ns}">'
        f"{wb_pr}"
        f'<sheets>'
        f'<sheet name="预算明细" sheetId="1" r:id="rId1"/>'
        f'<sheet name="备注页" sheetId="2" r:id="rId2"/>'
        f"</sheets></workbook>"
    )
    rels_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<Relationships xmlns="{pkg_rel_ns}">'
        f'<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
        f'<Relationship Id="rId2" Target="/xl/worksheets/sheet2.xml"/>'
        f"</Relationships>"
    )
    shared_strings_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<sst xmlns="{main_ns}">'
        f"<si><t>项目名称</t></si>"
        f"<si><t>金额</t></si>"
        f"<si><t>截止日期</t></si>"
        f"<si><r><t>活动</t></r><r><t>海报印刷</t></r></si>"
        f"<si><t>已确认</t></si>"
        f"</sst>"
    )
    styles_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<styleSheet xmlns="{main_ns}">'
        f'<numFmts count="1"><numFmt numFmtId="164" formatCode="yyyy-mm-dd"/></numFmts>'
        f'<cellXfs count="2">'
        f'<xf numFmtId="0"/>'
        f'<xf numFmtId="164"/>'
        f"</cellXfs></styleSheet>"
    )
    # 45658 in Excel 1900 date system == 2025-01-01; in 1904 system 44196 == 2025-01-01.
    date_serial = "44196" if date1904 else "45658"
    sheet1_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<worksheet xmlns="{main_ns}"><sheetData>'
        f'<row r="1">'
        f'<c r="A1" t="s"><v>0</v></c>'
        f'<c r="B1" t="s"><v>1</v></c>'
        f'<c r="C1" t="s"><v>2</v></c>'
        f'<c r="D1" t="s"><v>4</v></c>'
        f"</row>"
        f'<row r="2">'
        f'<c r="A2" t="s"><v>3</v></c>'
        f'<c r="B2"><v>1280.0</v></c>'
        f'<c r="C2" s="1"><v>{date_serial}</v></c>'
        f'<c r="D2" t="b"><v>1</v></c>'
        f"</row>"
        f'<row r="3">'
        f'<c r="A3" t="inlineStr"><is><t>场地租赁</t></is></c>'
        f'<c r="C3" t="str"><v>待定</v></c>'
        f"</row>"
        f"</sheetData></worksheet>"
    )
    sheet2_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<worksheet xmlns="{main_ns}"><sheetData>'
        f'<row r="1"><c r="A1" t="inlineStr"><is><t>负责人</t></is></c><c r="B1" t="inlineStr"><is><t>王芳</t></is></c></row>'
        f"</sheetData></worksheet>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/workbook.xml", workbook_xml.encode("utf-8"))
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml.encode("utf-8"))
        zf.writestr("xl/sharedStrings.xml", shared_strings_xml.encode("utf-8"))
        zf.writestr("xl/styles.xml", styles_xml.encode("utf-8"))
        zf.writestr("xl/worksheets/sheet1.xml", sheet1_xml.encode("utf-8"))
        zf.writestr("xl/worksheets/sheet2.xml", sheet2_xml.encode("utf-8"))
    return buf.getvalue()


def _make_pptx_bytes() -> bytes:
    a_ns = "http://schemas.openxmlformats.org/drawingml/2006/main"
    p_ns = "http://schemas.openxmlformats.org/presentationml/2006/main"
    slide1 = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<p:sld xmlns:p="{p_ns}" xmlns:a="{a_ns}"><p:cSld><p:spTree>'
        f"<p:sp><p:txBody><a:p><a:r><a:t>第一页标题</a:t></a:r></a:p></p:txBody></p:sp>"
        f"</p:spTree></p:cSld></p:sld>"
    )
    slide2 = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<p:sld xmlns:p="{p_ns}" xmlns:a="{a_ns}"><p:cSld><p:spTree>'
        f"<p:sp><p:txBody><a:p><a:r><a:t>第二页结论</a:t></a:r></a:p></p:txBody></p:sp>"
        f"</p:spTree></p:cSld></p:sld>"
    )
    slide10 = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<p:sld xmlns:p="{p_ns}" xmlns:a="{a_ns}"><p:cSld><p:spTree>'
        f"<p:sp><p:txBody><a:p><a:r><a:t>第十页附录</a:t></a:r></a:p></p:txBody></p:sp>"
        f"</p:spTree></p:cSld></p:sld>"
    )
    notes1 = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<p:notes xmlns:p="{p_ns}" xmlns:a="{a_ns}"><p:cSld><p:spTree>'
        f"<p:sp><p:txBody><a:p><a:r><a:t>开场强调预算上限</a:t></a:r></a:p></p:txBody></p:sp>"
        f"</p:spTree></p:cSld></p:notes>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ppt/slides/slide10.xml", slide10.encode("utf-8"))
        zf.writestr("ppt/slides/slide2.xml", slide2.encode("utf-8"))
        zf.writestr("ppt/slides/slide1.xml", slide1.encode("utf-8"))
        zf.writestr("ppt/notesSlides/notesSlide1.xml", notes1.encode("utf-8"))
    return buf.getvalue()


def _make_pdf_bytes(pages_text: list[str], *, password: str | None = None) -> bytes:
    """Create a real valid PDF with Helvetica text streams (or blank scanned-like pages)."""
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    for text in pages_text:
        page = writer.add_blank_page(width=595, height=842)
        if text:
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            font_ref = writer._add_object(font)
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
            )
            safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password:
        writer.encrypt(password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_png_bytes(width: int = 320, height: int = 180) -> bytes:
    # Minimal valid PNG header + IHDR + IEND (parses cleanly in header inspector).
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", len(ihdr_data))
        + b"IHDR"
        + ihdr_data
        + b"\x00\x00\x00\x00"
        + b"\x00\x00\x00\x00IEND\xaeB`\x82"
    )


def _make_jpeg_bytes(width: int = 640, height: int = 480) -> bytes:
    sof0 = struct.pack(">BHHB", 8, height, width, 3) + b"\x01\x11\x00\x02\x11\x00\x03\x11\x00"
    return b"\xff\xd8\xff\xc0" + struct.pack(">H", len(sof0) + 2) + sof0 + b"\xff\xd9"


def _make_gif_bytes(width: int = 120, height: int = 90) -> bytes:
    return b"GIF89a" + struct.pack("<HH", width, height) + b"\x00\x00\x00;"


def _make_bmp_bytes(width: int = 200, height: int = 100) -> bytes:
    return b"BM" + b"\x00" * 16 + struct.pack("<ii", width, height) + b"\x00" * 10


class DocumentParsingUnitTest(unittest.TestCase):
    def test_docx_parsing_structure_tables_deleted_footnotes_and_media(self):
        data = _make_docx_bytes(
            heading="季度复盘",
            paragraphs=("本周进展顺利。",),
            deleted_text="不应出现的删改痕迹",
            table_rows=[["负责人", "事项"], ["李华", "场地确认"]],
            footnote="内部测算口径",
            comment=("王芳", "需要同步给组长"),
            with_media=True,
        )
        parsed = parse_bytes(data, "季度复盘.docx")
        self.assertEqual(parsed.kind, "document")
        self.assertEqual(parsed.ext, ".docx")
        self.assertIn("# 季度复盘", parsed.text)
        self.assertIn("本周进展顺利。", parsed.text)
        self.assertNotIn("不应出现的删改痕迹", parsed.text)
        self.assertIn("| 负责人 | 事项 |", parsed.text)
        self.assertIn("| 李华 | 场地确认 |", parsed.text)
        self.assertIn("内部测算口径", parsed.text)
        self.assertIn("王芳：需要同步给组长", parsed.text)
        self.assertEqual(parsed.meta["tables"], 1)
        self.assertEqual(parsed.meta["embedded_images"], 1)
        self.assertTrue(any("内嵌图片" in w for w in parsed.warnings))

    def test_xlsx_parsing_multi_sheet_sparse_cols_and_dates(self):
        for date1904 in (False, True):
            data = _make_xlsx_bytes(date1904=date1904)
            parsed = parse_bytes(data, "活动预算.xlsx")
            self.assertEqual(parsed.kind, "document")
            self.assertEqual(parsed.meta["sheet_count"], 2)
            self.assertIn("## 工作表：预算明细", parsed.text)
            self.assertIn("## 工作表：备注页", parsed.text)
            self.assertIn("活动海报印刷", parsed.text)
            self.assertIn("1280", parsed.text)
            self.assertIn("2025-01-01", parsed.text)
            self.assertIn("TRUE", parsed.text)
            # Sparse column C3 ("待定") must remain in column 3 after empty B3!
            self.assertIn("| 场地租赁 |  | 待定 |", parsed.text)
            self.assertIn("王芳", parsed.text)

    def test_excel_elapsed_time_and_percent(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(_make_xlsx_bytes())) as src, zipfile.ZipFile(buf, "w") as out:
            for name in src.namelist():
                xml = src.read(name).decode()
                if name == "xl/styles.xml":
                    xml = xml.replace('cellXfs count="2"', 'cellXfs count="4"').replace(
                        "</cellXfs>", '<xf numFmtId="46"/><xf numFmtId="10"/></cellXfs>')
                if name == "xl/worksheets/sheet1.xml":
                    xml = xml.replace("</sheetData>", '<row r="6"><c r="A6" s="2"><v>1.5</v></c>'
                                      '<c r="B6" s="3"><v>0.15</v></c></row></sheetData>')
                out.writestr(name, xml)
        text = parse_bytes(buf.getvalue(), "工时.xlsx").text
        self.assertIn("36:00:00", text)
        self.assertIn("15.00%", text)
        self.assertIn("2025-01-01", text)

    def test_pptx_reordered_slides_and_linked_notes(self):
        buf = io.BytesIO(_make_pptx_bytes())
        with zipfile.ZipFile(buf, "a") as z:
            z.writestr("ppt/presentation.xml", '<presentation xmlns:r="urn:rels"><sldIdLst>'
                       '<sldId r:id="b"/><sldId r:id="a"/></sldIdLst></presentation>')
            z.writestr("ppt/_rels/presentation.xml.rels", '<Relationships>'
                       '<Relationship Type="urn:test/slide" Id="a" Target="slides/slide1.xml"/>'
                       '<Relationship Type="urn:test/slide" Id="b" Target="/ppt/slides/slide2.xml"/>'
                       '</Relationships>')
            z.writestr("ppt/slides/_rels/slide2.xml.rels", '<Relationships>'
                       '<Relationship Type="urn:test/notesSlide" Id="n" Target="../notesSlides/notesSlide1.xml"/>'
                       '</Relationships>')
        text = parse_bytes(buf.getvalue(), "重排.pptx").text
        first, second = text.split("## 第 2 页")
        self.assertIn("第二页结论", first)
        self.assertIn("开场强调预算上限", first)
        self.assertIn("第一页标题", second)
        self.assertNotIn("附录", text)

    def test_pptx_parsing_numeric_slide_order_and_notes(self):
        data = _make_pptx_bytes()
        parsed = parse_bytes(data, "方案汇报.pptx")
        self.assertEqual(parsed.meta["slides"], 3)
        pos1 = parsed.text.index("## 第 1 页")
        pos2 = parsed.text.index("## 第 2 页")
        pos10 = parsed.text.index("## 第 10 页")
        self.assertTrue(pos1 < pos2 < pos10)
        self.assertIn("开场强调预算上限", parsed.text)

    def test_pdf_extraction_removes_embedded_nuls_without_losing_text_or_spacing(self):
        from unittest.mock import patch

        pdf = _make_pdf_bytes(["Sample"])
        with patch("pypdf.PageObject.extract_text", return_value="\x00会\x00议\x00纪\x00要\n\x00研\x00发\x00部 Q2"):
            parsed = parse_bytes(pdf, "notes.pdf")
        self.assertIn("会议纪要\n研发部 Q2", parsed.text)
        self.assertNotIn("\x00", parsed.text)

    def test_pdf_parsing_text_scanned_warning_and_encrypted_rejection(self):
        pdf_bytes = _make_pdf_bytes(["Budget Report Page 1 Total 5000", "Action Items Page 2 Deadline Friday"])
        parsed = parse_bytes(pdf_bytes, "report.pdf")
        self.assertEqual(parsed.kind, "document")
        self.assertEqual(parsed.meta["pages"], 2)
        self.assertFalse(parsed.meta["scanned_likely"])
        self.assertIn("Budget Report Page 1", parsed.text)
        self.assertIn("## 第 2 页", parsed.text)

        scanned_bytes = _make_pdf_bytes(["", ""])
        scanned = parse_bytes(scanned_bytes, "scan.pdf")
        self.assertTrue(scanned.meta["scanned_likely"])
        self.assertTrue(any("扫描" in w for w in scanned.warnings))

        encrypted_bytes = _make_pdf_bytes(["Secret"], password="my-secret-password")
        with self.assertRaisesRegex(ValueError, "加密|密码"):
            parse_bytes(encrypted_bytes, "locked.pdf")

        with self.assertRaisesRegex(ValueError, "PDF"):
            parse_bytes(b"not a real pdf", "fake.pdf")

    def test_csv_gb18030_and_raster_images_and_security_guards(self):
        csv_bytes = "姓名,城市,预算\n张明,北京,3000\n李华,上海,4500\n".encode("gb18030")
        csv_doc = parse_bytes(csv_bytes, "名单.csv")
        self.assertIn("| 张明 | 北京 | 3000 |", csv_doc.text)

        for name, raw, fmt, dims in (
            ("shot.png", _make_png_bytes(800, 600), "PNG", (800, 600)),
            ("photo.jpg", _make_jpeg_bytes(1024, 768), "JPEG", (1024, 768)),
            ("anim.gif", _make_gif_bytes(120, 90), "GIF", (120, 90)),
            ("old.bmp", _make_bmp_bytes(200, 100), "BMP", (200, 100)),
        ):
            img = parse_bytes(raw, name)
            self.assertEqual(img.kind, "image")
            self.assertEqual(img.meta["image_format"], fmt)
            self.assertEqual((img.meta["width"], img.meta["height"]), dims)
            self.assertEqual(img.image_base64, base64.b64encode(raw).decode("ascii"))

        # Disguised non-image file rejected.
        with self.assertRaisesRegex(ValueError, "图片格式"):
            parse_bytes(b"<html>not an image</html>", "evil.png")

        # Legacy binary office extensions give clear actionable Chinese error.
        for legacy in ("old.doc", "old.xls", "old.ppt"):
            with self.assertRaisesRegex(ValueError, "另存为"):
                parse_bytes(b"\xd0\xcf\x11\xe0dummy", legacy)

        # Zip path traversal inside malicious .docx rejected.
        bad_zip = io.BytesIO()
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("../escape.xml", b"<x/>")
        with self.assertRaisesRegex(ValueError, "不安全"):
            parse_bytes(bad_zip.getvalue(), "malicious.docx")

        # Zip bomb (huge uncompressed stream) rejected before reading.
        bomb_zip = io.BytesIO()
        with zipfile.ZipFile(bomb_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("word/document.xml", b"A" * (MAX_ZIP_UNCOMPRESSED_BYTES + 1024))
        with self.assertRaisesRegex(ValueError, "体积过大"):
            parse_bytes(bomb_zip.getvalue(), "bomb.docx")


class MultimodalHarnessAndApiTest(unittest.IsolatedAsyncioTestCase):
    async def test_workspace_tools_read_search_and_protect_office_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws_dir = Path(tmp) / "workspace"
            ws_dir.mkdir()
            (ws_dir / "方案.docx").write_bytes(
                _make_docx_bytes(heading="春季招募", paragraphs=("关键暗号 ALPHA9981 已确认。",))
            )
            (ws_dir / "预算.xlsx").write_bytes(_make_xlsx_bytes())
            (ws_dir / "说明.pdf").write_bytes(_make_pdf_bytes(["PDF_KEY_4422 verified"]))
            (ws_dir / "截图.png").write_bytes(_make_png_bytes(640, 360))

            registry = create_default_registry(ws_dir)
            allowed = {"read_file", "search_files", "apply_patch", "write_file"}

            # 1. read_file parses .docx, .xlsx, .pdf and inspects .png metadata.
            for fname, expected in (
                ("方案.docx", "ALPHA9981"),
                ("预算.xlsx", "活动海报印刷"),
                ("说明.pdf", "PDF_KEY_4422"),
                ("截图.png", "640"),
            ):
                ev = await registry.execute(
                    "read_file",
                    {"path": fname, "start_line": 1, "end_line": 60},
                    allowed_tools=allowed,
                    approved_tools=set(),
                    calls_used=0,
                    max_calls=8,
                )
                self.assertEqual(ev.status, "completed", ev.reason)
                self.assertIn(expected, ev.output)

            # 2. search_files finds keywords inside Word, Excel, and PDF.
            for query, expected_path in (
                ("ALPHA9981", "方案.docx"),
                ("活动海报印刷", "预算.xlsx"),
                ("PDF_KEY_4422", "说明.pdf"),
            ):
                ev = await registry.execute(
                    "search_files",
                    {"query": query},
                    allowed_tools=allowed,
                    approved_tools=set(),
                    calls_used=0,
                    max_calls=8,
                )
                self.assertEqual(ev.status, "completed")
                self.assertIn(expected_path, ev.output)

            # 3. apply_patch and write_file refuse to corrupt binary office files.
            patch_ev = await registry.execute(
                "apply_patch",
                {"path": "方案.docx", "target": "x", "replacement": "y"},
                allowed_tools=allowed,
                approved_tools={"apply_patch"},
                calls_used=0,
                max_calls=8,
                approval_mode="auto_edit",
            )
            self.assertEqual(patch_ev.status, "error")
            self.assertIn("暂不支持", patch_ev.reason)

            write_ev = await registry.execute(
                "write_file",
                {"path": "预算.xlsx", "content": "plain text"},
                allowed_tools=allowed,
                approved_tools={"write_file"},
                calls_used=0,
                max_calls=8,
                approval_mode="auto_edit",
            )
            self.assertEqual(write_ev.status, "error")
            self.assertIn("暂不支持", write_ev.reason)

    async def test_vision_preflight_blocks_text_only_model_and_forwards_images_to_vision_model(self):
        captured_payloads: list[dict] = []

        def ollama_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "text-only:7b", "size": 100, "capabilities": ["completion"]},
                            {"name": "qwen2.5vl:7b", "size": 200, "capabilities": ["completion", "vision"]},
                        ]
                    },
                )
            if request.url.path == "/api/chat":
                payload = json.loads(request.content)
                captured_payloads.append(payload)
                body = (
                    json.dumps({"message": {"content": "我看到了这张 PNG 图片。"}, "done": True, "eval_count": 10})
                    + "\n"
                )
                return httpx.Response(200, text=body)
            return httpx.Response(404)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            storage = Storage(root / "assistant.db")
            tools = create_default_registry(root / "workspace")
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(ollama_handler),
                base_url="http://127.0.0.1:11434",
            ) as client:
                harness = AgentHarness(
                    storage=storage,
                    ollama=Ollama(client),
                    mock_model=MockModel(chunk_delay_s=0.0),
                    tools=tools,
                )
                img_raw = _make_png_bytes(400, 300)
                att = harness.parse_and_store_upload("通知截图.png", img_raw)

                # 1. Text-only model must fail honestly with MODEL_NO_VISION + preserve_input=True.
                evs_blocked = [
                    ev
                    async for ev in harness.run_stream(
                        HarnessRequest(
                            model="text-only:7b",
                            message="图里写了什么？",
                            attachment_ids=[att.id],
                        )
                    )
                ]
                err = next(e for e in evs_blocked if e["type"] == "error")
                self.assertEqual(err["code"], "MODEL_NO_VISION")
                self.assertTrue(err["preserve_input"])
                self.assertIn("qwen2.5vl:7b", err["error"])
                self.assertEqual(len(captured_payloads), 0)

                # 2. Vision-capable model receives raw base64 in message.images, while SQLite audit redacts it.
                evs_ok = [
                    ev
                    async for ev in harness.run_stream(
                        HarnessRequest(
                            model="qwen2.5vl:7b",
                            message="",
                            attachment_ids=[att.id],
                        )
                    )
                ]
                done = next(e for e in evs_ok if e["type"] == "done")
                self.assertEqual(done["status"], "completed")
                self.assertEqual(done["metrics"]["attached_image_count"], 1)

                sent_user = captured_payloads[0]["messages"][-1]
                self.assertIn("images", sent_user)
                self.assertEqual(sent_user["images"][0], base64.b64encode(img_raw).decode("ascii"))

                audit = storage.get_audit_run(done["run_id"])
                self.assertIsNotNone(audit)
                audit_json = json.dumps(audit.prompt_snapshot, ensure_ascii=False)
                self.assertNotIn(base64.b64encode(img_raw).decode("ascii"), audit_json)
                self.assertIn("image_base64_omitted", audit_json)

                # Saved message metadata also never stores raw image base64.
                msgs = storage.list_messages(done["session_id"])
                self.assertEqual(msgs[0].role, "user")
                self.assertNotIn("image_base64", json.dumps(msgs[0].metadata))

    def test_http_api_multimodal_upload_chat_followup_and_workspace_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_env = {k: os.environ.get(k) for k in ("CE_DATA_DIR", "CE_WORKSPACE_DIR", "CE_SAFE_MODE", "CE_MOCK_DELAY_S")}
            ws_dir = Path(tmp) / "workspace"
            ws_dir.mkdir()
            (ws_dir / "会议纪要.docx").write_bytes(
                _make_docx_bytes(heading="周会", paragraphs=("张明周三交稿，预算 2400 元。",))
            )
            (ws_dir / "示例图.png").write_bytes(_make_png_bytes(300, 200))

            os.environ["CE_DATA_DIR"] = tmp
            os.environ["CE_WORKSPACE_DIR"] = str(ws_dir)
            os.environ["CE_SAFE_MODE"] = "0"
            os.environ["CE_MOCK_DELAY_S"] = "0"
            try:
                with TestClient(app, base_url="http://127.0.0.1:8765") as client:
                    home = client.get("/")
                    self.assertEqual(home.status_code, 200)
                    headers = {"X-CE-Token": home.headers["X-CE-Token"]}

                    # Unauthenticated upload blocked.
                    r_unauth = client.post("/api/attachments/parse", content=b"abc")
                    self.assertEqual(r_unauth.status_code, 403)

                    # Upload Excel file via raw binary stream.
                    xlsx_bytes = _make_xlsx_bytes()
                    r_up = client.post(
                        "/api/attachments/parse",
                        headers={**headers, "X-CE-Filename": "%E9%A2%84%E7%AE%97.xlsx"},
                        content=xlsx_bytes,
                    )
                    self.assertEqual(r_up.status_code, 200, r_up.text)
                    att_xlsx = r_up.json()
                    self.assertEqual(att_xlsx["name"], "预算.xlsx")
                    self.assertEqual(att_xlsx["kind"], "document")
                    self.assertIn("2 个工作表", att_xlsx["summary"])

                    # Preview full parsed attachment.
                    r_prev = client.get(f"/api/attachments/{att_xlsx['id']}", headers=headers)
                    self.assertEqual(r_prev.status_code, 200)
                    self.assertIn("活动海报印刷", r_prev.json()["text"])

                    # Workspace multimodal preview for .docx and .png.
                    r_ws_doc = client.get("/api/workspace/file?path=%E4%BC%9A%E8%AE%AE%E7%BA%AA%E8%A6%81.docx", headers=headers)
                    self.assertEqual(r_ws_doc.status_code, 200)
                    self.assertEqual(r_ws_doc.json()["kind"], "document")
                    self.assertIn("预算 2400 元", r_ws_doc.json()["content"])

                    r_ws_img = client.get("/api/workspace/file?path=%E7%A4%BA%E4%BE%8B%E5%9B%BE.png", headers=headers)
                    self.assertEqual(r_ws_img.status_code, 200)
                    self.assertEqual(r_ws_img.json()["kind"], "image")
                    self.assertTrue(r_ws_img.json()["image_data_url"].startswith("data:image/png;base64,"))

                    # Attach workspace image directly via /api/attachments/from-workspace.
                    r_from_ws = client.post(
                        "/api/attachments/from-workspace",
                        headers=headers,
                        json={"path": "示例图.png"},
                    )
                    self.assertEqual(r_from_ws.status_code, 200)
                    att_img = r_from_ws.json()
                    self.assertEqual(att_img["kind"], "image")

                    # Send multimodal chat turn (Excel + Image) to MockModel.
                    r_chat = client.post(
                        "/api/harness/chat",
                        headers=headers,
                        json={
                            "model": MOCK_MODEL_ID,
                            "message": "帮我核对这张表和截图",
                            "attachment_ids": [att_xlsx["id"], att_img["id"]],
                        },
                    )
                    self.assertEqual(r_chat.status_code, 200)
                    events = [json.loads(line) for line in r_chat.iter_lines() if line.strip()]
                    answer = "".join(e.get("text", "") for e in events if e.get("type") == "text")
                    done = next(e for e in events if e.get("type") == "done")
                    self.assertEqual(done["status"], "completed")
                    self.assertIn("活动海报印刷", answer)
                    self.assertIn("视觉图片（1 张）", answer)
                    self.assertEqual(done["metrics"]["attached_doc_count"], 1)
                    self.assertEqual(done["metrics"]["attached_image_count"], 1)

                    # Follow-up Turn 2 in same session retains Excel context in prompt snapshot.
                    r_turn2 = client.post(
                        "/api/harness/chat",
                        headers=headers,
                        json={
                            "session_id": done["session_id"],
                            "model": MOCK_MODEL_ID,
                            "message": "上一份表里的金额是多少？",
                        },
                    )
                    self.assertEqual(r_turn2.status_code, 200)
                    events2 = [json.loads(line) for line in r_turn2.iter_lines() if line.strip()]
                    done2 = next(e for e in events2 if e.get("type") == "done")
                    audit2 = client.get(f"/api/runs/{done2['run_id']}", headers=headers).json()
                    self.assertIn("活动海报印刷", json.dumps(audit2["prompt_snapshot"], ensure_ascii=False))

                    # Path traversal blocked on /api/attachments/from-workspace.
                    r_escape = client.post(
                        "/api/attachments/from-workspace",
                        headers=headers,
                        json={"path": "../assistant.db"},
                    )
                    self.assertEqual(r_escape.status_code, 400)

                    # Rewind preserves still-cached attachments for clean regeneration.
                    r_rewind = client.post(f"/api/sessions/{done['session_id']}/rewind", headers=headers)
                    self.assertEqual(r_rewind.status_code, 200)
                    # Turn 2 had no attachments; rewind again to turn 1 which had att_xlsx and att_img.
                    r_rewind1 = client.post(f"/api/sessions/{done['session_id']}/rewind", headers=headers)
                    self.assertEqual(r_rewind1.status_code, 200)
                    rewound_ids = [a["id"] for a in r_rewind1.json().get("attachments", [])]
                    self.assertIn(att_xlsx["id"], rewound_ids)
                    self.assertIn(att_img["id"], rewound_ids)

                    # Delete attachment endpoint works.
                    r_del = client.delete(f"/api/attachments/{att_xlsx['id']}", headers=headers)
                    self.assertTrue(r_del.json()["deleted"])
                    self.assertEqual(client.get(f"/api/attachments/{att_xlsx['id']}", headers=headers).status_code, 404)
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_safe_mode_blocks_external_workspace_attachment(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_env = {k: os.environ.get(k) for k in ("CE_DATA_DIR", "CE_WORKSPACE_DIR", "CE_SAFE_MODE", "CE_MOCK_DELAY_S")}
            safe_ws = Path(tmp) / "safe_ws"
            ext_ws = Path(tmp) / "external_dir"
            safe_ws.mkdir()
            ext_ws.mkdir()
            (ext_ws / "secret.docx").write_bytes(_make_docx_bytes(paragraphs=("绝密内容",)))

            os.environ["CE_DATA_DIR"] = tmp
            os.environ["CE_WORKSPACE_DIR"] = str(safe_ws)
            os.environ["CE_SAFE_MODE"] = "1"
            os.environ["CE_MOCK_DELAY_S"] = "0"
            try:
                with TestClient(app, base_url="http://127.0.0.1:8766") as client:
                    home = client.get("/")
                    headers = {"X-CE-Token": home.headers["X-CE-Token"]}
                    res = client.post(
                        "/api/attachments/from-workspace",
                        headers=headers,
                        json={"path": "secret.docx", "workspace_dir": str(ext_ws)},
                    )
                    self.assertEqual(res.status_code, 400)
                    self.assertIn("安全隔离模式", res.json()["detail"])
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
