import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook

from apps.assistant.api import app
from christmas_eve.table_analysis import (
    FilterCondition,
    TableAnalysisSpec,
    analyze_table_bytes,
    export_analysis_result_bytes,
)
from christmas_eve.tools import ToolRuntimeContext, WorkspaceSandbox, create_default_registry


def _make_10k_sales_xlsx() -> bytes:
    """Create a real 10,000-row multi-sheet Excel workbook to verify full-table analysis beyond 300-row preview cap."""
    wb = Workbook()
    ws = wb.active
    ws.title = "销售明细"
    ws.append(["订单号", "地区", "品类", "销售额", "上期销售额", "备注"])
    regions = ["华东", "华南", "华北", "西南"]
    cats = ["办公", "家居"]
    for i in range(10_000):
        reg = regions[i % 4]
        cat = cats[i % 2]
        # Exact known sum: 华东=100, 华南=200, 华北=300, 西南=400 (2500 rows each!)
        amt = (i % 4 + 1) * 100
        prev = 100
        ws.append([f"ORD-{i:05d}", reg, cat, amt, prev, "" if i % 10 != 0 else "重点"])
    ws2 = wb.create_sheet("月度对比")
    ws2.append(["月份", "上月", "本月"])
    ws2.append(["2026-01", 1000, 1250])
    ws2.append(["2026-02", 0, 500])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


class TableAnalysisTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.workspace_dir = self.data_dir / "workspace"
        self.workspace_dir.mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()

    def test_10000_row_excel_groupby_filter_sort_dedup_change_rate_and_export(self):
        xlsx_bytes = _make_10k_sales_xlsx()

        # 1. Group-by across ALL 10,000 rows (NOT capped at 300!)
        res = analyze_table_bytes(
            xlsx_bytes,
            "销售记录.xlsx",
            TableAnalysisSpec(
                operation="group_by",
                sheet_name="销售明细",
                group_by=["地区"],
                metric_columns=["销售额"],
                aggregations=["sum", "avg", "min", "max"],
                sort_by="销售额_求和",
                sort_order="desc",
            ),
        )
        self.assertEqual(res["total_rows_loaded"], 10_000)
        self.assertEqual(res["rows_processed"], 10_000)
        self.assertFalse(res["truncated"])
        self.assertEqual(res["available_sheets"], ["销售明细", "月度对比"])

        groups = {g["地区"]: g for g in res["summary"]["groups"]}
        self.assertEqual(groups["西南"]["销售额_求和"], 1_000_000.0)
        self.assertEqual(groups["华北"]["销售额_求和"], 750_000.0)
        self.assertEqual(groups["华南"]["销售额_求和"], 500_000.0)
        self.assertEqual(groups["华东"]["销售额_求和"], 250_000.0)
        self.assertEqual(groups["西南"]["销售额_占比"], "40.00%")
        self.assertEqual(groups["华东"]["销售额_平均值"], 100.0)

        # Export result to .xlsx and verify both result & transparency metadata sheets!
        fname, _, out_xlsx = export_analysis_result_bytes(res, fmt="xlsx")
        self.assertTrue(fname.endswith(".xlsx"))
        wb_out = load_workbook(io.BytesIO(out_xlsx))
        self.assertEqual(len(wb_out.sheetnames), 2)
        self.assertEqual(wb_out[wb_out.sheetnames[0]]["A2"].value, "西南")

        # 2. Multi-sheet selection + change_rate (including zero-base anomaly reporting!)
        cr = analyze_table_bytes(
            xlsx_bytes,
            "销售记录.xlsx",
            TableAnalysisSpec(
                operation="change_rate",
                sheet_name="月度对比",
                label_column="月份",
                base_column="上月",
                compare_column="本月",
            ),
        )
        self.assertEqual(cr["sheet_name"], "月度对比")
        self.assertEqual(cr["summary"]["rows"][0]["变化率"], "+25.00%")
        self.assertIn("无法计算", cr["summary"]["rows"][1]["变化率"])
        self.assertTrue(any("基准列为 0" in a for a in cr["anomalies"]))

        # 3. Filter + Deduplicate + Null stats on CSV
        csv_data = (
            "姓名,部门,分数\n"
            "张三,研发,90\n"
            "张三,研发,90\n"
            "李四,市场,\n"
            "王五,研发,85\n"
        ).encode("utf-8-sig")
        dedup = analyze_table_bytes(
            csv_data,
            "成绩.csv",
            TableAnalysisSpec(
                operation="deduplicate",
                filters=[FilterCondition(column="部门", op="eq", value="研发")],
                dedup_columns=["姓名", "部门"],
            ),
        )
        self.assertEqual(dedup["rows_processed"], 3)
        self.assertEqual(dedup["summary"]["duplicates_removed"], 1)
        self.assertEqual(dedup["summary"]["unique_rows"], 2)

        nulls = analyze_table_bytes(csv_data, "成绩.csv", TableAnalysisSpec(operation="null_stats"))
        score_col = next(c for c in nulls["summary"]["columns"] if c["column"] == "分数")
        self.assertEqual(score_col["null_count"], 1)

    async def test_analyze_table_tool_and_http_api(self):
        xlsx_bytes = _make_10k_sales_xlsx()
        (self.workspace_dir / "销售.xlsx").write_bytes(xlsx_bytes)

        registry = create_default_registry(self.workspace_dir, self.data_dir / "drafts")
        ctx = ToolRuntimeContext(workspace=WorkspaceSandbox(self.workspace_dir))
        ev = await registry.execute(
            "analyze_table",
            {
                "path": "销售.xlsx",
                "operation": "summary_stats",
                "metric_columns": ["销售额"],
            },
            allowed_tools={"analyze_table"},
            approved_tools=set(),
            calls_used=0,
            max_calls=5,
            ctx=ctx,
        )
        self.assertEqual(ev.status, "completed")
        self.assertIn("2500000", ev.output)

        with patch.dict(os.environ, {"CE_DATA_DIR": str(self.data_dir), "CE_WORKSPACE_DIR": str(self.workspace_dir)}):
            with TestClient(app) as client:
                token = client.get("/").headers["X-CE-Token"]
                headers = {"X-CE-Token": token}
                # Upload attachment -> analyze full 10,000 rows via attachment_id -> export CSV!
                up = client.post(
                    "/api/attachments/parse",
                    content=xlsx_bytes,
                    headers={**headers, "X-CE-Filename": "sales10k.xlsx"},
                )
                self.assertEqual(up.status_code, 200)
                att_id = up.json()["id"]
                conflict = client.post(
                    "/api/tables/analyze", headers=headers,
                    json={"attachment_id": att_id, "workspace_path": "不存在/销售.xlsx",
                          "spec": {"operation": "overview"}},
                )
                self.assertEqual(conflict.status_code, 400)

                r = client.post(
                    "/api/tables/analyze",
                    json={
                        "attachment_id": att_id,
                        "spec": {
                            "operation": "group_by",
                            "group_by": ["地区"],
                            "metric_columns": ["销售额"],
                        },
                        "export_format": "csv",
                    },
                    headers=headers,
                )
                self.assertEqual(r.status_code, 200)
                csv_out = r.content.decode("utf-8-sig")
                self.assertIn("西南", csv_out)
                self.assertIn("1000000", csv_out)

    async def test_issue9_ai_authorized_attachment_resolution_isolation_ambiguity_and_expiry(self):
        import json
        from christmas_eve.context import build_context
        from christmas_eve.documents import AttachmentStore, parse_bytes

        # Build a 1,000-row CSV with amounts 1..1000 (exact sum = 500500)
        csv_lines = ["序号,金额"] + [f"{i},{i}" for i in range(1, 1001)]
        csv_bytes = "\n".join(csv_lines).encode("utf-8-sig")
        csv2_bytes = "名称,数值\nA,10\nB,20\n".encode("utf-8-sig")

        store = AttachmentStore()
        att1 = store.add(parse_bytes(csv_bytes, "销售记录1000行.csv"), raw_bytes=csv_bytes)
        att2 = store.add(parse_bytes(csv2_bytes, "备选明细.csv"), raw_bytes=csv2_bytes)
        other_bytes = "机密,值\nX,999\n".encode("utf-8-sig")
        att_other = store.add(parse_bytes(other_bytes, "他人机密表.csv"), raw_bytes=other_bytes)

        # 1. Context prompt exposes [attachment_id="..."] for AI tool calling!
        plan = build_context(
            system_instruction="简洁",
            history_messages=[],
            user_text="计算总金额",
            memories=[],
            attachments=[att1.to_message_metadata()],
            num_ctx=8192,
        )
        prompt_text = "\n".join(str(m.get("content", "")) for m in plan.messages)
        self.assertIn(f'attachment_id="{att1.id}"', prompt_text)

        registry = create_default_registry(self.workspace_dir, self.data_dir / "drafts")
        ctx_single = ToolRuntimeContext(
            workspace=WorkspaceSandbox(self.workspace_dir),
            authorized_attachments=[att1],
        )

        # 2. Exact attachment_id, filename, natural ordinal ("第一份"), deictic ("这份表格"), and empty auto-resolve ALL compute 500500 / 1000 rows!
        for call_args in (
            {"attachment_id": att1.id, "operation": "summary_stats", "metric_columns": ["金额"]},
            {"path": "销售记录1000行.csv", "operation": "summary_stats", "metric_columns": ["金额"]},
            {"attachment_id": "第一份表格", "operation": "summary_stats", "metric_columns": ["金额"]},
            {"attachment_id": "这份表格", "operation": "summary_stats", "metric_columns": ["金额"]},
            {"operation": "summary_stats", "metric_columns": ["金额"]},
        ):
            ev = await registry.execute(
                "analyze_table",
                call_args,
                allowed_tools={"analyze_table"},
                approved_tools=set(),
                calls_used=0,
                max_calls=5,
                ctx=ctx_single,
            )
            self.assertEqual(ev.status, "completed", f"Failed with args={call_args}: {ev.output}")
            parsed = json.loads(ev.output)
            self.assertEqual(parsed["rows_processed"], 1000)
            self.assertEqual(parsed["summary"]["stats"][0]["sum"], 500500.0)

        # 3. Guessing an unauthorized attachment_id from another session MUST be rejected!
        ev_unauth = await registry.execute(
            "analyze_table",
            {"attachment_id": att_other.id, "operation": "overview"},
            allowed_tools={"analyze_table"},
            approved_tools=set(),
            calls_used=0,
            max_calls=5,
            ctx=ctx_single,
        )
        self.assertEqual(ev_unauth.status, "error")
        self.assertIn("未授权", ev_unauth.reason)

        # 4. Multiple authorized tables without explicit target MUST ask to disambiguate!
        ctx_multi = ToolRuntimeContext(
            workspace=WorkspaceSandbox(self.workspace_dir),
            authorized_attachments=[att1, att2],
        )
        ev_ambig = await registry.execute(
            "analyze_table",
            {"operation": "overview"},
            allowed_tools={"analyze_table"},
            approved_tools=set(),
            calls_used=0,
            max_calls=5,
            ctx=ctx_multi,
        )
        self.assertEqual(ev_ambig.status, "error")
        self.assertIn("多份表格", ev_ambig.reason)

        # 5. Expired raw attachment reports honestly without faking from preview!
        ctx_expired = ToolRuntimeContext(
            workspace=WorkspaceSandbox(self.workspace_dir),
            authorized_attachments=[],
            expired_tabular_names=["历史销售.xlsx"],
        )
        ev_exp = await registry.execute(
            "analyze_table",
            {"operation": "overview"},
            allowed_tools={"analyze_table"},
            approved_tools=set(),
            calls_used=0,
            max_calls=5,
            ctx=ctx_expired,
        )
        self.assertEqual(ev_exp.status, "error")
        self.assertIn("过期", ev_exp.reason)

    async def test_issue11_mixed_types_nulls_last_asc_desc_and_date_json_serialization(self):
        import json
        from datetime import date, datetime

        wb = Workbook()
        ws = wb.active
        ws.title = "复杂混合表"
        ws.append(["项目", "金额", "日期", "状态"])
        ws.append(["A项", 200, datetime(2026, 5, 10, 0, 0), True])
        ws.append(["B项", "待定", date(2026, 5, 1), False])
        ws.append(["C项", None, None, None])
        ws.append(["D项", 50, datetime(2026, 5, 3, 14, 30), True])
        ws.append(["E项", "", date(2026, 5, 8), ""])
        ws.append(["F项", 1000, datetime(2026, 5, 2, 0, 0), True])
        buf = io.BytesIO()
        wb.save(buf)
        xlsx_bytes = buf.getvalue()

        # 1. Mixed numbers + '待定' + nulls sort ASC -> zero TypeError, nulls ALWAYS LAST!
        res_asc = analyze_table_bytes(
            xlsx_bytes,
            "复杂混合.xlsx",
            TableAnalysisSpec(operation="filter_sort", sort_by="金额", sort_order="asc"),
        )
        asc_rows = res_asc["summary"]["preview_rows"]
        asc_vals = [r["金额"] for r in asc_rows]
        self.assertEqual(asc_vals[:4], [50, 200, 1000, "待定"])
        self.assertIn(asc_vals[4], (None, ""))
        self.assertIn(asc_vals[5], (None, ""))

        # 2. Mixed numbers + '待定' + nulls sort DESC -> zero TypeError, nulls STILL LAST (NOT first!)
        res_desc = analyze_table_bytes(
            xlsx_bytes,
            "复杂混合.xlsx",
            TableAnalysisSpec(operation="filter_sort", sort_by="金额", sort_order="desc"),
        )
        desc_rows = res_desc["summary"]["preview_rows"]
        desc_vals = [r["金额"] for r in desc_rows]
        self.assertEqual(desc_vals[0], "待定")
        self.assertEqual(desc_vals[1:4], [1000, 200, 50])
        self.assertIn(desc_vals[4], (None, ""))
        self.assertIn(desc_vals[5], (None, ""))

        # 3. Date sorting + JSON serialization via analyze_table tool succeeds cleanly!
        (self.workspace_dir / "复杂混合.xlsx").write_bytes(xlsx_bytes)
        registry = create_default_registry(self.workspace_dir, self.data_dir / "drafts")
        ctx = ToolRuntimeContext(workspace=WorkspaceSandbox(self.workspace_dir))
        ev = await registry.execute(
            "analyze_table",
            {"path": "复杂混合.xlsx", "operation": "filter_sort", "sort_by": "日期", "sort_order": "desc"},
            allowed_tools={"analyze_table"},
            approved_tools=set(),
            calls_used=0,
            max_calls=5,
            ctx=ctx,
        )
        self.assertEqual(ev.status, "completed")
        parsed = json.loads(ev.output)
        dates_desc = [r["日期"] for r in parsed["summary"]["preview_rows"]]
        self.assertEqual(dates_desc[0], "2026-05-10")
        self.assertEqual(dates_desc[2], "2026-05-03 14:30:00")
        self.assertIsNone(dates_desc[-1], "日期降序排列时空值必须排在最后")

    async def test_final4_analyze_table_disambiguates_duplicate_filenames_and_rejects_missing_explicit_file(self):
        import json
        from christmas_eve.documents import AttachmentStore, parse_bytes

        store = AttachmentStore()
        csv_a = "项,金额\nA,40\nB,60\n".encode("utf-8-sig")  # sum = 100
        csv_b = "项,金额\nX,400\nY,500\n".encode("utf-8-sig")  # sum = 900
        att_a = store.add(parse_bytes(csv_a, "sales.csv"), raw_bytes=csv_a)
        att_b = store.add(parse_bytes(csv_b, "sales.csv"), raw_bytes=csv_b)
        self.assertNotEqual(att_a.id, att_b.id)

        registry = create_default_registry(self.workspace_dir, self.data_dir / "drafts")

        # 1. Two authorized attachments with the EXACT SAME filename "sales.csv":
        #    passing filename via path OR attachment_id MUST raise ambiguity error listing BOTH unique IDs!
        ctx_dup = ToolRuntimeContext(
            workspace=WorkspaceSandbox(self.workspace_dir),
            authorized_attachments=[att_a, att_b],
        )
        for ambiguous_args in (
            {"path": "sales.csv", "operation": "summary_stats", "metric_columns": ["金额"]},
            {"attachment_id": "sales.csv", "operation": "summary_stats", "metric_columns": ["金额"]},
            {"attachment_id": "这份表格", "operation": "summary_stats", "metric_columns": ["金额"]},
        ):
            ev = await registry.execute(
                "analyze_table",
                ambiguous_args,
                allowed_tools={"analyze_table"},
                approved_tools=set(),
                calls_used=0,
                max_calls=5,
                ctx=ctx_dup,
            )
            self.assertEqual(ev.status, "error", f"同名或歧义引用绝不能静默选第一份: {ambiguous_args}")
            self.assertIn(att_a.id, ev.reason)
            self.assertIn(att_b.id, ev.reason)

        # Selecting by unique attachment_id MUST succeed and compute the EXACT target (att_b -> 900)!
        ev_exact = await registry.execute(
            "analyze_table",
            {"attachment_id": att_b.id, "operation": "summary_stats", "metric_columns": ["金额"]},
            allowed_tools={"analyze_table"},
            approved_tools=set(),
            calls_used=0,
            max_calls=5,
            ctx=ctx_dup,
        )
        self.assertEqual(ev_exact.status, "completed")
        self.assertEqual(json.loads(ev_exact.output)["summary"]["stats"][0]["sum"], 900.0)

        # 2. Single authorized attachment "actual_report.csv", explicitly requesting a NON-EXISTENT filename
        #    (even if the name contains "表格"/"csv"/"excel"!) MUST error, NEVER silently analyze actual_report.csv!
        att_only = store.add(parse_bytes(csv_a, "actual_report.csv"), raw_bytes=csv_a)
        ctx_one = ToolRuntimeContext(
            workspace=WorkspaceSandbox(self.workspace_dir),
            authorized_attachments=[att_only],
        )
        for missing_args in (
            {"path": "missing_table.csv", "operation": "summary_stats", "metric_columns": ["金额"]},
            {"attachment_id": "不存在的表格.xlsx", "operation": "summary_stats", "metric_columns": ["金额"]},
            {"path": "其他excel.xlsx", "operation": "overview"},
            {"attachment_id": "不存在的csv表", "operation": "overview"},
        ):
            ev_miss = await registry.execute(
                "analyze_table",
                missing_args,
                allowed_tools={"analyze_table"},
                approved_tools=set(),
                calls_used=0,
                max_calls=5,
                ctx=ctx_one,
            )
            self.assertEqual(ev_miss.status, "error", f"指定不存在的文件名绝不能回退到其他附件: {missing_args}")
            self.assertIn("未找到", ev_miss.reason)

        # 3. Pure vague deictic reference with a SINGLE authorized table STILL auto-resolves cleanly!
        for vague_args in (
            {"attachment_id": "这份表格", "operation": "summary_stats", "metric_columns": ["金额"]},
            {"operation": "summary_stats", "metric_columns": ["金额"]},
        ):
            ev_ok = await registry.execute(
                "analyze_table",
                vague_args,
                allowed_tools={"analyze_table"},
                approved_tools=set(),
                calls_used=0,
                max_calls=5,
                ctx=ctx_one,
            )
            self.assertEqual(ev_ok.status, "completed")
            self.assertEqual(json.loads(ev_ok.output)["summary"]["stats"][0]["sum"], 100.0)

    async def test_explicit_workspace_path_cannot_switch_to_a_same_named_upload(self):
        import json
        from christmas_eve.documents import AttachmentStore, parse_bytes

        csv = "项目,金额\n甲,100\n".encode("utf-8-sig")
        upload = AttachmentStore().add(parse_bytes(csv, "订单.csv"), raw_bytes=csv)
        ctx = ToolRuntimeContext(workspace=WorkspaceSandbox(self.workspace_dir), authorized_attachments=[upload])
        registry = create_default_registry(self.workspace_dir, self.data_dir / "drafts")

        async def analyze(**args):
            return await registry.execute(
                "analyze_table", {"operation": "summary_stats", "metric_columns": ["金额"], **args},
                allowed_tools={"analyze_table"}, approved_tools=set(), calls_used=0, max_calls=5, ctx=ctx,
            )

        for path in ("去年/订单.csv", r"去年\订单.csv", "./订单.csv", "../订单.csv", r"C:\订单.csv"):
            for arg in ("path", "attachment_id"):
                ev = await analyze(**{arg: path})
                self.assertEqual(ev.status, "error", (arg, path))
        self.assertEqual((await analyze(path="去年/订单.csv", attachment_id=upload.id)).status, "error")
        self.assertEqual((await analyze(path="订单.csv")).status, "completed")
        (self.workspace_dir / "订单.csv").write_bytes("项目,金额\n乙,900\n".encode("utf-8-sig"))
        (self.workspace_dir / "去年").mkdir()
        (self.workspace_dir / "去年" / "订单.csv").write_bytes("项目,金额\n丙,500\n".encode("utf-8-sig"))
        ambiguous = await analyze(path="订单.csv")
        self.assertEqual(ambiguous.status, "error")
        self.assertIn(upload.id, ambiguous.reason)
        for kwargs, amount in (({"path": "./订单.csv"}, 900), ({"attachment_id": upload.id}, 100),
                               ({"path": r"去年\订单.csv"}, 500)):
            ev = await analyze(**kwargs)
            self.assertEqual(ev.status, "completed", ev.reason)
            self.assertEqual(json.loads(ev.output)["summary"]["stats"][0]["sum"], amount)


if __name__ == "__main__":
    unittest.main()
