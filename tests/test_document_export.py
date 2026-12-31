import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from openpyxl import load_workbook

from apps.assistant.api import app
from christmas_eve.document_export import SheetData, export_document_bytes, extract_markdown_tables
from christmas_eve.documents import parse_bytes
from christmas_eve.harness import AgentHarness, FileConflictError
from christmas_eve.ollama import MockModel, Ollama
from christmas_eve.storage import Storage
from christmas_eve.tools import ToolRuntimeContext, WorkspaceSandbox, create_default_registry
import httpx


SAMPLE_MD = """# 2026年Q2项目会议纪要

参会人员：**张明**、**李华**、**王芳**

## 一、核心决议
- 确认采用无损对话压缩方案，历史原文永久留底
- 下周三前完成办公文档导出验证

## 二、行动清单
1. 张明负责审核预算表
2. 李华跟进供应商报价

## 三、预算明细表

| 部门 | 金额 | 占比 | 截止日期 | 备注 |
| --- | --- | --- | --- | --- |
| 研发部 | ¥12,500.50 | 45.5% | 2026-05-15 | 正常执行 |
| 市场部 | ¥8,200.00 | 30.0% | 2026-05-20 | =CMD_CALC() |
| 行政部 | ¥6,750.00 | 24.5% | 2026-05-25 | +HYPERLINK("http://evil") |
"""


class DocumentExportTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.workspace_dir = self.data_dir / "workspace"
        self.workspace_dir.mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()

    def test_docx_xlsx_pdf_csv_md_txt_roundtrip_and_formula_defense(self):
        # 1. Word (.docx) round-trip via our own parse_bytes!
        fname, mime, docx_bytes = export_document_bytes("docx", title="项目会议纪要", markdown_content=SAMPLE_MD)
        self.assertTrue(fname.endswith(".docx"))
        self.assertIn("wordprocessingml", mime)
        parsed_docx = parse_bytes(docx_bytes, fname)
        self.assertIn("2026年Q2项目会议纪要", parsed_docx.text)
        self.assertIn("无损对话压缩方案", parsed_docx.text)
        self.assertIn("研发部", parsed_docx.text)

        # 2. PDF (.pdf) round-trip with Chinese text via pypdf!
        pfname, pmime, pdf_bytes = export_document_bytes("pdf", title="项目会议纪要", markdown_content=SAMPLE_MD)
        self.assertTrue(pfname.endswith(".pdf"))
        self.assertEqual(pmime, "application/pdf")
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        parsed_pdf = parse_bytes(pdf_bytes, pfname)
        self.assertIn("会议纪要", parsed_pdf.text)
        self.assertIn("研发部", parsed_pdf.text)

        # 3. Multi-sheet Excel (.xlsx) with types, formatting, freeze header, auto-filter, & formula defense!
        sheets = [
            SheetData(
                name="销售汇总",
                headers=["区域", "销售额", "增长率", "日期", "外部输入"],
                rows=[
                    ["华东", "¥125,000.50", "12.5%", "2026-05-01", "=SUM(A1:A5)"],
                    ["华南", "98000", "-3.2%", "2026-05-02", "+1+1"],
                    ["华北", "-500", "0%", "2026-05-03", "@evil()"],
                ],
            ),
            SheetData(name="说明", headers=["项目", "内容"], rows=[["来源", "Ecphory 本地导出"]]),
        ]
        xfname, _, xlsx_bytes = export_document_bytes("xlsx", title="销售报表", sheets=sheets)
        wb = load_workbook(io.BytesIO(xlsx_bytes), data_only=False)
        self.assertEqual(wb.sheetnames, ["销售汇总", "说明"])
        ws = wb["销售汇总"]
        self.assertEqual(ws.freeze_panes, "A2")
        self.assertEqual(ws.auto_filter.ref, "A1:E4")
        # Numeric, percent, negative number parsed properly
        self.assertAlmostEqual(ws["B2"].value, 125000.50)
        self.assertAlmostEqual(ws["C2"].value, 0.125)
        self.assertEqual(ws["B4"].value, -500)
        # Formula injection strictly neutralized!
        self.assertTrue(str(ws["E2"].value).startswith("'="))
        self.assertTrue(str(ws["E3"].value).startswith("'+"))
        self.assertTrue(str(ws["E4"].value).startswith("'@"))

        # Also verify Markdown table auto-extraction to xlsx & csv
        tables = extract_markdown_tables(SAMPLE_MD)
        self.assertEqual(len(tables), 1)
        _, _, csv_bytes = export_document_bytes("csv", title="预算明细", markdown_content=SAMPLE_MD)
        csv_text = csv_bytes.decode("utf-8-sig")
        self.assertIn("研发部", csv_text)
        self.assertIn("'=CMD_CALC()", csv_text)
        self.assertIn("'+HYPERLINK", csv_text)

        # 4. Markdown & Plain Text
        _, _, md_bytes = export_document_bytes("md", title="纪要", markdown_content=SAMPLE_MD)
        _, _, txt_bytes = export_document_bytes("txt", title="纪要", markdown_content=SAMPLE_MD)
        self.assertIn("# 2026年Q2项目会议纪要", md_bytes.decode("utf-8"))
        self.assertNotIn("**张明**", txt_bytes.decode("utf-8"))
        self.assertIn("张明", txt_bytes.decode("utf-8"))

    async def test_workspace_create_office_tool_approval_undo_and_write_file_block(self):
        storage = Storage(self.data_dir / "assistant.db")
        registry = create_default_registry(self.workspace_dir, self.data_dir / "drafts")
        ws = WorkspaceSandbox(self.workspace_dir)
        ctx = ToolRuntimeContext(
            workspace=ws,
            session_id="s1",
            run_id="r1",
            record_change=lambda **kw: storage.add_file_change(**kw).id,
        )

        # Plain write_file STILL refuses binary Office files!
        blocked_plain = await registry.execute(
            "write_file",
            {"path": "bad.docx", "content": "plain text"},
            allowed_tools={"write_file"},
            approved_tools={"write_file"},
            calls_used=0,
            max_calls=5,
            ctx=ctx,
        )
        self.assertEqual(blocked_plain.status, "error")
        self.assertFalse((self.workspace_dir / "bad.docx").exists())

        # Dedicated create_office_document asks for approval in suggest mode!
        needs_apr = await registry.execute(
            "create_office_document",
            {"path": "会议纪要.docx", "title": "会议纪要", "content": SAMPLE_MD},
            allowed_tools={"create_office_document"},
            approved_tools=set(),
            calls_used=0,
            max_calls=5,
            approval_mode="suggest",
            ctx=ctx,
        )
        self.assertEqual(needs_apr.status, "needs_approval")
        self.assertFalse((self.workspace_dir / "会议纪要.docx").exists())

        # Approved execution creates real .docx + records Undo snapshot!
        ok = await registry.execute(
            "create_office_document",
            {"path": "会议纪要.docx", "title": "会议纪要", "content": SAMPLE_MD},
            allowed_tools={"create_office_document"},
            approved_tools={"create_office_document"},
            calls_used=0,
            max_calls=5,
            approval_mode="suggest",
            ctx=ctx,
        )
        self.assertEqual(ok.status, "completed")
        out_path = self.workspace_dir / "会议纪要.docx"
        self.assertTrue(out_path.is_file())
        self.assertIn("研发部", parse_bytes(out_path.read_bytes(), "会议纪要.docx").text)

        # External modification triggers FileConflictError on Undo, force=True overrides, and Undo removes file!
        def fail_handler(req):
            raise httpx.ConnectError("Offline", request=req)

        async with httpx.AsyncClient(transport=httpx.MockTransport(fail_handler), base_url="http://127.0.0.1:11434") as cli:
            harness = AgentHarness(
                storage=storage,
                ollama=Ollama(cli),
                mock_model=MockModel(chunk_delay_s=0.001),
                tools=registry,
                default_workspace=self.workspace_dir,
            )
            orig_bytes = out_path.read_bytes()
            out_path.write_bytes(orig_bytes + b"tampered")
            with self.assertRaises(FileConflictError):
                harness.revert_file_change(ok.change_id, force=False)
            reverted = harness.revert_file_change(ok.change_id, force=True)
            self.assertTrue(reverted["reverted"])
            self.assertFalse(out_path.exists())

    def test_export_http_endpoints(self):
        with patch.dict(
            os.environ,
            {"CE_DATA_DIR": str(self.data_dir), "CE_WORKSPACE_DIR": str(self.workspace_dir)},
        ):
            with TestClient(app) as client:
                token = client.get("/").headers["X-CE-Token"]
                headers = {"X-CE-Token": token}

                r = client.post(
                    "/api/export/document",
                    json={"format": "docx", "title": "测试报告", "content": SAMPLE_MD},
                    headers=headers,
                )
                self.assertEqual(r.status_code, 200)
                self.assertIn("研发部", parse_bytes(r.content, "测试报告.docx").text)

                s = app.state.storage.create_session("导出会话", trust_zone="mock")
                app.state.storage.add_message(s.id, "user", "你好，请记录项目计划")
                app.state.storage.add_message(s.id, "assistant", "已记录：2026年Q2完成交付。")
                r2 = client.get(f"/api/sessions/{s.id}/export?fmt=pdf", headers=headers)
                self.assertEqual(r2.status_code, 200)
                self.assertTrue(r2.content.startswith(b"%PDF-"))

                nb = app.state.storage.create_notebook("工作笔记本")
                nt = app.state.storage.create_notebook_note(nb.id, title="周报", content=SAMPLE_MD)
                r3 = client.get(f"/api/notebooks/{nb.id}/export?fmt=docx&note_id={nt.id}", headers=headers)
                self.assertEqual(r3.status_code, 200)
                self.assertIn("2026年Q2项目会议纪要", parse_bytes(r3.content, "周报.docx").text)

    def test_issue10_excel_export_preserves_leading_zeros_long_ids_and_numeric_roundtrip(self):
        from datetime import date

        sheets = [
            SheetData(
                name="学号与账单",
                headers=["学号", "工号", "邮编", "长订单号", "金额", "占比", "日期", "恶意公式"],
                rows=[
                    ["00123", "0123", "00001", "123456789012345678", "¥1,250.50", "45.5%", "2026-05-01", "=SUM(E2:E2)"],
                    ["000456", "007", "071000", "9876543210987654", "880", "100%", "2026-05-02", "+CMD()"],
                ],
            )
        ]
        fname, _, xlsx_bytes = export_document_bytes("xlsx", title="编号保真测试", sheets=sheets)
        wb = load_workbook(io.BytesIO(xlsx_bytes), data_only=False)
        ws = wb["学号与账单"]

        # Leading-zero IDs and 16+/18-digit IDs MUST remain exact text strings with '@' format!
        self.assertEqual(ws["A2"].value, "00123")
        self.assertIsInstance(ws["A2"].value, str)
        self.assertEqual(ws["A2"].number_format, "@")
        self.assertEqual(ws["B2"].value, "0123")
        self.assertEqual(ws["C2"].value, "00001")
        self.assertEqual(ws["D2"].value, "123456789012345678")
        self.assertEqual(ws["A3"].value, "000456")
        self.assertEqual(ws["D3"].value, "9876543210987654")

        # Genuine numeric / currency / percent / date cells stay native Excel types!
        self.assertAlmostEqual(ws["E2"].value, 1250.50)
        self.assertAlmostEqual(ws["F2"].value, 0.455)
        self.assertEqual(ws["E3"].value, 880)
        g2_val = ws["G2"].value
        self.assertEqual(g2_val.date() if hasattr(g2_val, "date") else g2_val, date(2026, 5, 1))

        # Formula injection remains strictly neutralized!
        self.assertTrue(str(ws["H2"].value).startswith("'="))
        self.assertTrue(str(ws["H3"].value).startswith("'+"))

        # Round-trip through Ecphory's own document parser also preserves leading zeros!
        parsed = parse_bytes(xlsx_bytes, fname)
        self.assertIn("00123", parsed.text)
        self.assertIn("0123", parsed.text)
        self.assertIn("123456789012345678", parsed.text)


if __name__ == "__main__":
    unittest.main()
