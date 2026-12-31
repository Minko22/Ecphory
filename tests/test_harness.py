import asyncio
import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from apps.assistant.api import app
from christmas_eve.context import build_context, trim_working_messages
from christmas_eve.harness import AgentHarness, FileConflictError, HarnessRequest
from christmas_eve.memory import texts_conflict
from christmas_eve.ollama import MOCK_MODEL_ID, MockModel, Ollama
from christmas_eve.storage import Storage
from christmas_eve.tools import (
    EmptyArgs,
    ToolDefinition,
    ToolOutcome,
    ToolRuntimeContext,
    WorkspaceSandbox,
    create_default_registry,
    ensure_sample_workspace,
)


class HarnessCoreTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.db_path = self.data_dir / "assistant.db"
        self.workspace_dir = self.data_dir / "workspace"
        self.drafts_dir = self.data_dir / "drafts"
        ensure_sample_workspace(self.workspace_dir)

    def tearDown(self):
        self._tmp.cleanup()

    def _make_offline_ollama(self) -> tuple[httpx.AsyncClient, Ollama]:
        def fail_handler(req):
            raise httpx.ConnectError("Connection refused", request=req)

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(fail_handler),
            base_url="http://127.0.0.1:11434",
        )
        return client, Ollama(client)

    async def test_scenario_a_memory_restart_update_and_canary_purge(self):
        client, ollama = self._make_offline_ollama()
        try:
            storage = Storage(self.db_path)
            mem = storage.create_memory(
                "整理会议记录时，先列待办人和截止日期，并用标记 CANARY_9481",
                category="preference",
                scope="会议",
                source_note="测试录入",
            )

            storage2 = Storage(self.db_path)
            harness = AgentHarness(
                storage=storage2,
                ollama=ollama,
                mock_model=MockModel(chunk_delay_s=0.001),
                tools=create_default_registry(self.workspace_dir, self.drafts_dir),
                default_workspace=self.workspace_dir,
            )

            events = [
                ev
                async for ev in harness.run_stream(
                    HarnessRequest(
                        model=MOCK_MODEL_ID,
                        message="请帮我整理这份会议记录：张三负责联系供应商，截止日期未定。",
                    )
                )
            ]
            done = [e for e in events if e.get("type") == "done"][-1]
            reply = "".join(e.get("text", "") for e in events if e.get("type") == "text")
            self.assertEqual(done["status"], "completed")
            self.assertGreater(done["metrics"]["tps"], 0)
            self.assertEqual(len(done["cited_memories"]), 1)
            self.assertEqual(done["cited_memories"][0]["id"], mem.id)
            self.assertIn("待办人", reply)
            self.assertIn("待确认", reply)

            updated = storage2.update_memory(
                mem.id,
                content="整理会议记录时，所有回复必须附带 CANARY_V2",
                scope="会议",
            )
            self.assertIsNotNone(updated)
            self.assertEqual(updated.version, 2)

            events2 = [
                ev
                async for ev in harness.run_stream(
                    HarnessRequest(
                        model=MOCK_MODEL_ID,
                        message="再帮我整理一次会议纪要：李四跟进测试。",
                    )
                )
            ]
            reply2 = "".join(e.get("text", "") for e in events2 if e.get("type") == "text")
            self.assertIn("CANARY_V2", reply2)

            self.assertTrue(storage2.delete_memory(mem.id, purge_disk=True))
            self.assertEqual(storage2.list_memories(), [])

            for audit in storage2.list_audit_runs():
                snap_str = json.dumps(audit.prompt_snapshot, ensure_ascii=False)
                self.assertNotIn("CANARY_9481", snap_str)
                self.assertNotIn("CANARY_V2", snap_str)
                self.assertNotIn(mem.id, audit.cited_memory_ids)

            raw_db = self.db_path.read_bytes()
            self.assertNotIn(b"CANARY_9481", raw_db)

            storage3 = Storage(self.db_path)
            harness3 = AgentHarness(
                storage=storage3,
                ollama=ollama,
                mock_model=MockModel(chunk_delay_s=0.001),
                tools=create_default_registry(self.workspace_dir, self.drafts_dir),
                default_workspace=self.workspace_dir,
            )
            events3 = [
                ev
                async for ev in harness3.run_stream(
                    HarnessRequest(
                        model=MOCK_MODEL_ID,
                        message="请整理会议记录：王五准备演示文稿。",
                    )
                )
            ]
            done3 = [e for e in events3 if e.get("type") == "done"][-1]
            reply3 = "".join(e.get("text", "") for e in events3 if e.get("type") == "text")
            self.assertEqual(done3["cited_memories"], [])
            self.assertNotIn("CANARY_9481", reply3)
            self.assertNotIn("CANARY_V2", reply3)
        finally:
            await client.aclose()

    async def test_scenario_b_offline_no_silent_fallback_and_cancel(self):
        client, ollama = self._make_offline_ollama()
        try:
            storage = Storage(self.db_path)
            harness = AgentHarness(
                storage=storage,
                ollama=ollama,
                mock_model=MockModel(chunk_delay_s=0.05),
                tools=create_default_registry(self.workspace_dir, self.drafts_dir),
                default_workspace=self.workspace_dir,
            )

            err_events = [
                ev
                async for ev in harness.run_stream(
                    HarnessRequest(model="smtek/Qwen4-35B-A3B:IQ4_XS", message="你好")
                )
            ]
            self.assertEqual(len(err_events), 1)
            self.assertEqual(err_events[0]["type"], "error")
            self.assertEqual(err_events[0]["code"], "OLLAMA_UNAVAILABLE")
            self.assertTrue(err_events[0]["preserve_input"])

            collected = []
            async for ev in harness.run_stream(
                HarnessRequest(
                    model=MOCK_MODEL_ID,
                    message="这是一段用来测试中途停止生成是否能够立即释放锁的较长消息" * 4,
                    think=True,
                )
            ):
                collected.append(ev)
                if ev.get("type") == "run_started":
                    run_id = ev["run_id"]
                if ev.get("type") == "text":
                    self.assertTrue(harness.cancel_run(run_id))

            done = [e for e in collected if e.get("type") == "done"][-1]
            self.assertEqual(done["status"], "cancelled")
            self.assertFalse(harness._lock.locked())
            audit = storage.get_audit_run(done["run_id"])
            self.assertIsNotNone(audit)
            self.assertEqual(audit.status, "cancelled")
        finally:
            await client.aclose()

    async def test_scenario_c_ephemeral_one_time_and_scope_exclusion(self):
        client, ollama = self._make_offline_ollama()
        try:
            storage = Storage(self.db_path)
            storage.create_memory("我平时非常喜欢吃麻辣烫", scope="饮食", category="fact")
            storage.create_memory("整理会议记录时，先列待办人和截止日期", scope="会议", category="preference")

            harness = AgentHarness(
                storage=storage,
                ollama=ollama,
                mock_model=MockModel(chunk_delay_s=0.001),
                tools=create_default_registry(self.workspace_dir, self.drafts_dir),
                default_workspace=self.workspace_dir,
            )

            ev1 = [
                ev
                async for ev in harness.run_stream(
                    HarnessRequest(
                        ephemeral=True,
                        model=MOCK_MODEL_ID,
                        message="整理一下这个会议记录",
                        one_time_instruction="今天这一次请用英文回答",
                    )
                )
            ]
            done1 = [e for e in ev1 if e.get("type") == "done"][-1]
            reply1 = "".join(e.get("text", "") for e in ev1 if e.get("type") == "text")
            self.assertTrue(done1["ephemeral"])
            self.assertIn("Mock English Reply", reply1)
            self.assertEqual(len(done1["cited_memories"]), 1)
            self.assertEqual(done1["cited_memories"][0]["scope"], "会议")
            self.assertEqual(done1["metrics"]["excluded_memory_count"], 1)
            self.assertEqual(storage.list_sessions(), [])
            self.assertEqual(storage.list_audit_runs(), [])

            ev2 = [
                ev
                async for ev in harness.run_stream(
                    HarnessRequest(
                        session_id=done1["session_id"],
                        ephemeral=True,
                        model=MOCK_MODEL_ID,
                        message="再帮我整理一段普通想法",
                    )
                )
            ]
            reply2 = "".join(e.get("text", "") for e in ev2 if e.get("type") == "text")
            self.assertNotIn("Mock English Reply", reply2)
        finally:
            await client.aclose()

    async def test_codex_multistep_plan_interactive_approval_and_undo(self):
        client, ollama = self._make_offline_ollama()
        try:
            storage = Storage(self.db_path)
            harness = AgentHarness(
                storage=storage,
                ollama=ollama,
                mock_model=MockModel(chunk_delay_s=0.001),
                tools=create_default_registry(self.workspace_dir, self.drafts_dir),
                default_workspace=self.workspace_dir,
            )

            # 1. Suggest mode: pauses for approval, user REJECTS -> file NOT created!
            events_reject = []
            async for ev in harness.run_stream(
                HarnessRequest(
                    model=MOCK_MODEL_ID,
                    message="请帮我整理工作区文档并输出待办清单",
                    approval_mode="suggest",
                )
            ):
                events_reject.append(ev)
                if ev.get("type") == "approval_required":
                    self.assertIn("整理结果-会议待办.md", ev["summary"])
                    self.assertIn("+", ev["diff_preview"])
                    self.assertTrue(harness.decide_approval(ev["approval_id"], approve=False))

            self.assertFalse((self.workspace_dir / "整理结果-会议待办.md").exists())
            reply_rej = "".join(e.get("text", "") for e in events_reject if e.get("type") == "text")
            self.assertIn("拒绝", reply_rej)

            # 2. Suggest mode: pauses for approval, user APPROVES -> file created + AGENTS.md loaded + plan updated + 1-click Undo!
            events_ok = []
            change_id = None
            plan_updates = []
            async for ev in harness.run_stream(
                HarnessRequest(
                    model=MOCK_MODEL_ID,
                    message="请帮我整理工作区文档并输出待办清单",
                    approval_mode="suggest",
                )
            ):
                events_ok.append(ev)
                if ev.get("type") == "plan_update":
                    plan_updates.append(ev["steps"])
                if ev.get("type") == "approval_required":
                    self.assertTrue(harness.decide_approval(ev["approval_id"], approve=True))
                if ev.get("type") == "tool_event" and ev["event"].get("change_id"):
                    change_id = ev["event"]["change_id"]

            created_file = self.workspace_dir / "整理结果-会议待办.md"
            self.assertTrue(created_file.is_file())
            self.assertGreaterEqual(len(plan_updates), 3)
            self.assertTrue(all(s["status"] == "completed" for s in plan_updates[-1]))
            self.assertIsNotNone(change_id)

            done_ok = [e for e in events_ok if e.get("type") == "done"][-1]
            self.assertEqual(done_ok["metrics"]["agents_md_loaded"], "AGENTS.md")

            # 3. 1-click Undo deletes newly created file cleanly!
            reverted = harness.revert_file_change(change_id)
            self.assertTrue(reverted["reverted"])
            self.assertFalse(created_file.exists())
        finally:
            await client.aclose()

    async def test_workspace_sandbox_patch_delete_undo_and_compaction(self):
        client, ollama = self._make_offline_ollama()
        try:
            storage = Storage(self.db_path)
            registry = create_default_registry(self.workspace_dir, self.drafts_dir)
            harness = AgentHarness(
                storage=storage,
                ollama=ollama,
                mock_model=MockModel(chunk_delay_s=0.001),
                tools=registry,
                default_workspace=self.workspace_dir,
            )
            ws = WorkspaceSandbox(self.workspace_dir)
            ctx = ToolRuntimeContext(
                workspace=ws,
                session_id="s1",
                run_id="r1",
                record_change=lambda **kw: storage.add_file_change(**kw).id,
            )

            # Path traversal strictly blocked.
            escape = await registry.execute(
                "read_file",
                {"path": "../assistant.db"},
                allowed_tools={"read_file"},
                approved_tools=set(),
                calls_used=0,
                max_calls=5,
                ctx=ctx,
            )
            self.assertEqual(escape.status, "error")
            self.assertIn("超出当前安全工作区", escape.reason)

            # Patch in auto_edit mode succeeds without asking & records undo snapshot.
            orig = (self.workspace_dir / "示例-本周会议记录.md").read_text(encoding="utf-8")
            patched = await registry.execute(
                "apply_patch",
                {
                    "path": "示例-本周会议记录.md",
                    "target": "具体完成时间还没定。",
                    "replacement": "具体完成时间：待确认。",
                },
                allowed_tools={"apply_patch"},
                approved_tools=set(),
                calls_used=0,
                max_calls=5,
                approval_mode="auto_edit",
                ctx=ctx,
            )
            self.assertEqual(patched.status, "completed")
            self.assertIsNotNone(patched.change_id)
            self.assertIn("待确认", (self.workspace_dir / "示例-本周会议记录.md").read_text(encoding="utf-8"))

            # Undo restores exact original text.
            harness.revert_file_change(patched.change_id)
            self.assertEqual((self.workspace_dir / "示例-本周会议记录.md").read_text(encoding="utf-8"), orig)

            # Delete ALWAYS requires confirmation even in auto_edit mode!
            del_blocked = await registry.execute(
                "delete_file",
                {"path": "示例-本周会议记录.md"},
                allowed_tools={"delete_file"},
                approved_tools=set(),
                calls_used=0,
                max_calls=5,
                approval_mode="auto_edit",
                ctx=ctx,
            )
            self.assertEqual(del_blocked.status, "needs_approval")
            self.assertTrue((self.workspace_dir / "示例-本周会议记录.md").exists())

            # Lossless session compaction creates a traceable summary while keeping 100% of original messages intact.
            sess = storage.create_session("长会话压缩", trust_zone="mock")
            orig_msgs = []
            for idx in range(5):
                orig_msgs.append(
                    storage.add_message(
                        sess.id,
                        "user",
                        f"问题 {idx}：需要保留原始记录并记录活动预算 {5000 + idx * 100} 元。" + ("这是一段用于测试无损上下文压缩的较长背景说明与活动细节描述。" * 4),
                    )
                )
                orig_msgs.append(
                    storage.add_message(
                        sess.id,
                        "assistant",
                        f"回答 {idx}：已收到并整理相关活动安排。" + ("详细回复说明与执行建议内容用于模拟真实长对话轮次。" * 4),
                    )
                )
            res = await harness.compact_session(sess.id, keep_tail=4)
            self.assertEqual(res["compacted"], 6)
            after_msgs = storage.list_messages(sess.id)
            self.assertEqual(len(after_msgs), 10)
            self.assertEqual([m.id for m in after_msgs], [m.id for m in orig_msgs])
            self.assertEqual([m.content for m in after_msgs], [m.content for m in orig_msgs])
            comps = storage.list_compactions(sess.id, only_active=True)
            self.assertEqual(len(comps), 1)
            self.assertEqual(comps[0].covered_count, 6)
            self.assertEqual(comps[0].covered_message_ids, [m.id for m in orig_msgs[:6]])
        finally:
            await client.aclose()

    async def test_context_budget_trimming_and_static_prefix(self):
        storage = Storage(self.db_path)
        sess = storage.create_session("长对话测试", trust_zone="mock")
        for idx in range(10):
            storage.add_message(sess.id, "user", f"旧轮次问题 {idx}：" + ("测试内容" * 120))
            storage.add_message(sess.id, "assistant", f"旧轮次回答 {idx}：" + ("回复内容" * 120))

        m1 = storage.create_memory("规则一", scope="global")
        plan1 = build_context(
            system_instruction="保持简洁",
            history_messages=storage.list_messages(sess.id),
            user_text="最新问题",
            memories=[m1],
            model_id="qwen4-64k:latest",
            execution_location="本机 Ollama (127.0.0.1)",
            workspace_dir=str(self.workspace_dir),
            agents_md_name="AGENTS.md",
            agents_md_content="规则内容",
            num_ctx=2048,
            reserve_output_tokens=512,
        )
        self.assertIn("qwen4-64k:latest", plan1.messages[0]["content"])
        self.assertIn("本机 Ollama (127.0.0.1)", plan1.messages[0]["content"])
        self.assertEqual(plan1.agents_md_loaded, "AGENTS.md")
        self.assertGreater(plan1.trimmed_messages, 0)
        self.assertLessEqual(plan1.estimated_input_tokens, 2048 - 512 + 32)
        self.assertEqual(plan1.messages[1]["role"], "user")

        m2 = storage.create_memory("规则二", scope="global")
        plan2 = build_context(
            system_instruction="保持简洁",
            history_messages=storage.list_messages(sess.id),
            user_text="最新问题",
            memories=[m1, m2],
            model_id="qwen4-64k:latest",
            execution_location="本机 Ollama (127.0.0.1)",
            workspace_dir=str(self.workspace_dir),
            agents_md_name="AGENTS.md",
            agents_md_content="规则内容",
            num_ctx=2048,
            reserve_output_tokens=512,
        )
        self.assertEqual(plan1.messages[0], plan2.messages[0])

    async def test_tool_guardrails_whitelist_approval_timeout_and_cap(self):
        registry = create_default_registry(self.workspace_dir, self.drafts_dir)

        ok = await registry.execute(
            "safe_calculate",
            {"expression": "(100 + 20) * 0.5"},
            allowed_tools={"safe_calculate"},
            approved_tools=set(),
            calls_used=0,
            max_calls=3,
        )
        self.assertEqual(ok.status, "completed")
        self.assertIn("60", ok.output)

        denied = await registry.execute(
            "get_current_time",
            {},
            allowed_tools={"safe_calculate"},
            approved_tools=set(),
            calls_used=0,
            max_calls=3,
        )
        self.assertEqual(denied.status, "denied")

        blocked = await registry.execute(
            "save_draft_note",
            {"filename": "note1", "content": "hello"},
            allowed_tools={"save_draft_note"},
            approved_tools=set(),
            calls_used=0,
            max_calls=3,
        )
        self.assertEqual(blocked.status, "needs_approval")
        self.assertFalse((self.drafts_dir / "note1.md").exists())

        bad_path = await registry.execute(
            "save_draft_note",
            {"filename": "../escape", "content": "hello"},
            allowed_tools={"save_draft_note"},
            approved_tools={"save_draft_note"},
            calls_used=0,
            max_calls=3,
        )
        self.assertEqual(bad_path.status, "validation_error")

        saved = await registry.execute(
            "save_draft_note",
            {"filename": "note1", "content": "已确认草稿"},
            allowed_tools={"save_draft_note"},
            approved_tools={"save_draft_note"},
            calls_used=0,
            max_calls=3,
            ctx=ToolRuntimeContext(
                workspace=WorkspaceSandbox(self.workspace_dir),
                session_id="s_draft",
                run_id="r_draft",
                record_change=lambda **kw: Storage(self.db_path).add_file_change(**kw).id,
            ),
        )
        self.assertEqual(saved.status, "completed")
        self.assertIsNotNone(saved.change_id)
        self.assertEqual((self.drafts_dir / "note1.md").read_text(encoding="utf-8"), "已确认草稿")
        # Draft write is tracked in file_changes and supports 1-click Undo!
        client_tmp, ollama_tmp = self._make_offline_ollama()
        try:
            harness_tmp = AgentHarness(
                storage=Storage(self.db_path),
                ollama=ollama_tmp,
                mock_model=MockModel(chunk_delay_s=0.001),
                tools=registry,
                default_workspace=self.workspace_dir,
            )
            harness_tmp.revert_file_change(saved.change_id)
            self.assertFalse((self.drafts_dir / "note1.md").exists())
        finally:
            await client_tmp.aclose()

        capped = await registry.execute(
            "safe_calculate",
            {"expression": "1+1"},
            allowed_tools={"safe_calculate"},
            approved_tools=set(),
            calls_used=3,
            max_calls=3,
        )
        self.assertEqual(capped.status, "denied")

        async def _slow(_, __):
            await asyncio.sleep(0.5)
            return ToolOutcome(output="late")

        registry.register(
            ToolDefinition(
                name="slow_tool",
                label="慢工具",
                description="test timeout",
                risk_level="read_only",
                timeout_s=0.05,
                args_model=EmptyArgs,
                handler=_slow,
            )
        )
        timed_out = await registry.execute(
            "slow_tool",
            {},
            allowed_tools={"slow_tool"},
            approved_tools=set(),
            calls_used=0,
            max_calls=3,
        )
        self.assertEqual(timed_out.status, "timeout")

    def test_http_api_token_auth_workspace_and_end_to_end_mock_flow(self):
        prev_data = os.environ.get("CE_DATA_DIR")
        prev_ws = os.environ.get("CE_WORKSPACE_DIR")
        prev_delay = os.environ.get("CE_MOCK_DELAY_S")
        os.environ["CE_DATA_DIR"] = str(self.data_dir)
        os.environ["CE_WORKSPACE_DIR"] = str(self.workspace_dir)
        os.environ["CE_MOCK_DELAY_S"] = "0.001"
        try:
            with TestClient(app, base_url="http://127.0.0.1:8765") as client:
                self.assertEqual(client.get("/api/memories").status_code, 403)

                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                token = home.headers["X-CE-Token"]
                headers = {"X-CE-Token": token}

                boot = client.get("/api/bootstrap", headers=headers).raise_for_status().json()
                self.assertTrue(any(m["id"] == MOCK_MODEL_ID for m in boot["models"]))
                self.assertEqual(boot["workspace"]["agents_md"], "AGENTS.md")

                # Workspace file preview works; path escape rejected with 400.
                preview = client.get("/api/workspace/file?path=AGENTS.md", headers=headers).raise_for_status().json()
                self.assertIn("工作区协作规则", preview["content"])
                self.assertEqual(
                    client.get("/api/workspace/file?path=../assistant.db", headers=headers).status_code,
                    400,
                )

                # Ephemeral session cannot save memory.
                eph = client.post(
                    "/api/sessions",
                    headers=headers,
                    json={"mode": "ephemeral", "trust_zone": "mock"},
                ).raise_for_status().json()
                bad_mem = client.post(
                    "/api/memories",
                    headers=headers,
                    json={"content": "不该存入", "source_session_id": eph["id"]},
                )
                self.assertEqual(bad_mem.status_code, 400)

                # Tool loop works over HTTP NDJSON stream.
                res = client.post(
                    "/api/harness/chat",
                    headers=headers,
                    json={
                        "model": MOCK_MODEL_ID,
                        "message": "请帮我精确计算: (10 + 5) * 4",
                        "enabled_tools": ["safe_calculate"],
                    },
                )
                res.raise_for_status()
                events = [json.loads(line) for line in res.iter_lines() if line.strip()]
                tool_evs = [e["event"] for e in events if e.get("type") == "tool_event"]
                self.assertEqual(len(tool_evs), 1)
                self.assertEqual(tool_evs[0]["name"], "safe_calculate")
                self.assertEqual(tool_evs[0]["status"], "completed")
                self.assertIn("60", tool_evs[0]["output"])

                # Session rename & rewind APIs work cleanly.
                done_ev = [e for e in events if e.get("type") == "done"][-1]
                sid = done_ev["session_id"]
                renamed = client.patch(
                    f"/api/sessions/{sid}",
                    headers=headers,
                    json={"title": "预算核算记录"},
                ).raise_for_status().json()
                self.assertEqual(renamed["title"], "预算核算记录")

                rewound = client.post(
                    f"/api/sessions/{sid}/rewind",
                    headers=headers,
                ).raise_for_status().json()
                self.assertEqual(rewound["rewound"], 2)
                self.assertIn("精确计算", rewound["user_content"])
                after_sess = client.get(f"/api/sessions/{sid}", headers=headers).raise_for_status().json()
                self.assertEqual(after_sess["messages"], [])
        finally:
            for k, v in (("CE_DATA_DIR", prev_data), ("CE_WORKSPACE_DIR", prev_ws), ("CE_MOCK_DELAY_S", prev_delay)):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    async def test_audit_fixes_orphan_rollback_midrun_trim_conflict_undo_and_guard(self):
        # 1. Mid-run working_messages dynamic budget trimming.
        working = [
            {"role": "system", "content": "系统规则"},
            {"role": "user", "content": "很早以前的提问" * 200},
            {"role": "assistant", "content": "很早以前的回答" * 200},
            {"role": "user", "content": "当前多步任务"},
            {"role": "assistant", "content": ""},
            {"role": "tool", "content": "超长工具输出" * 600},
            {"role": "assistant", "content": ""},
            {"role": "tool", "content": "最新一步简短结果"},
        ]
        trimmed, count = trim_working_messages(working, num_ctx=2048, reserve_output_tokens=512)
        self.assertGreater(count, 0)
        self.assertEqual(trimmed[0]["role"], "system")
        self.assertIn("最新一步简短结果", trimmed[-1]["content"])

        # 2. Orphan user message rolled back on mid-stream Ollama failure.
        def failing_stream_handler(req):
            if req.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "m1", "size": 100, "details": {"family": "q", "parameter_size": "35B", "quantization_level": "IQ4_XS"}}, {"name": "m2", "size": 100, "details": {"family": "q", "parameter_size": "35B", "quantization_level": "IQ4_XS"}}]})
            if req.url.path == "/api/show":
                return httpx.Response(200, json={"capabilities": ["completion", "tools"]})
            return httpx.Response(200, text='{"error":"gpu oom"}\n')

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(failing_stream_handler),
            base_url="http://127.0.0.1:11434",
        )
        try:
            ollama = Ollama(client)
            # Duplicate-weight detection annotates note cleanly.
            infos = await ollama.model_infos()
            self.assertEqual(len(infos), 2)
            self.assertIn("底层权重相同", infos[0].note)

            storage = Storage(self.db_path)
            registry = create_default_registry(self.workspace_dir, self.drafts_dir)
            harness = AgentHarness(
                storage=storage,
                ollama=ollama,
                mock_model=MockModel(chunk_delay_s=0.001),
                tools=registry,
                default_workspace=self.workspace_dir,
            )

            # Forbidden OS root workspace rejected.
            with self.assertRaises(ValueError):
                harness.resolve_workspace(str(Path(self.workspace_dir).anchor))

            # Mid-stream failure with empty reply leaves ZERO orphan user message or empty session.
            evs = [
                ev
                async for ev in harness.run_stream(HarnessRequest(model="m1", message="测试失败回滚"))
            ]
            self.assertEqual(evs[-1]["type"], "error")
            self.assertTrue(evs[-1]["preserve_input"])
            self.assertEqual(storage.list_sessions(), [])

            # 3. Approval rejection carries user note into tool_event reason.
            rej_events = []
            async for ev in harness.run_stream(
                HarnessRequest(
                    model=MOCK_MODEL_ID,
                    message="请帮我整理工作区文档并输出待办清单",
                    approval_mode="suggest",
                )
            ):
                rej_events.append(ev)
                if ev.get("type") == "approval_required":
                    harness.decide_approval(ev["approval_id"], approve=False, note="表格多加一列备注")
            denied_tools = [e["event"] for e in rej_events if e.get("type") == "tool_event" and e["event"]["status"] == "denied"]
            self.assertTrue(any("表格多加一列备注" in t["reason"] for t in denied_tools))

            # 4. Undo conflict detection prevents blind overwrite unless force=True.
            ctx = ToolRuntimeContext(
                workspace=WorkspaceSandbox(self.workspace_dir),
                session_id="s_conf",
                run_id="r_conf",
                record_change=lambda **kw: storage.add_file_change(**kw).id,
            )
            orig = (self.workspace_dir / "示例-本周会议记录.md").read_text(encoding="utf-8")
            patched = await registry.execute(
                "apply_patch",
                {
                    "path": "示例-本周会议记录.md",
                    "target": "具体完成时间还没定。",
                    "replacement": "具体完成时间：待确认。",
                },
                allowed_tools={"apply_patch"},
                approved_tools=set(),
                calls_used=0,
                max_calls=5,
                approval_mode="auto_edit",
                ctx=ctx,
            )
            # Simulate user manually editing the file afterward.
            (self.workspace_dir / "示例-本周会议记录.md").write_text(orig + "\n用户手动补充的新一行\n", encoding="utf-8")
            with self.assertRaises(FileConflictError):
                harness.revert_file_change(patched.change_id, force=False)
            self.assertIn("用户手动补充的新一行", (self.workspace_dir / "示例-本周会议记录.md").read_text(encoding="utf-8"))
            # Forced revert succeeds cleanly.
            harness.revert_file_change(patched.change_id, force=True)
            self.assertEqual((self.workspace_dir / "示例-本周会议记录.md").read_text(encoding="utf-8"), orig)
        finally:
            await client.aclose()

    async def test_memory_2_auto_extract_conflict_revert_candidates_semantic_and_migration(self):
        # 1. Non-destructive schema migration on a legacy database without Memory 2.0 columns.
        legacy_db = self.data_dir / "legacy.db"
        conn = sqlite3.connect(legacy_db)
        try:
            conn.executescript(
                """
                CREATE TABLE memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'preference',
                    scope TEXT NOT NULL DEFAULT 'global',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    source_session_id TEXT,
                    source_message_id TEXT,
                    source_note TEXT NOT NULL DEFAULT '',
                    version INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO memories (id, content, category, scope, enabled, source_note, version, created_at, updated_at)
                VALUES ('mem_legacy01', '旧版保留记忆', 'preference', 'global', 1, '旧数据', 1, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
                """
            )
            conn.commit()
        finally:
            conn.close()

        migrated = Storage(legacy_db)
        kept = migrated.get_memory("mem_legacy01")
        self.assertIsNotNone(kept)
        self.assertEqual(kept.content, "旧版保留记忆")
        self.assertEqual(kept.origin, "manual")
        self.assertEqual(kept.use_count, 0)
        self.assertEqual(migrated.list_memory_candidates(), [])

        # 2. Auto extraction, deduplication, opposing-preference conflict update & 1-click revert.
        client, ollama = self._make_offline_ollama()
        try:
            storage = Storage(self.db_path)
            harness = AgentHarness(
                storage=storage,
                ollama=ollama,
                mock_model=MockModel(chunk_delay_s=0.001),
                tools=create_default_registry(self.workspace_dir, self.drafts_dir),
                default_workspace=self.workspace_dir,
            )

            # Ephemeral session & one-time instruction are strictly blocked.
            eph_res = await harness.extract_memories_for_turn(
                session_id="eph_secret01",
                user_message="我是园艺新手，以后请按季节整理",
                assistant_reply="好的",
                model=MOCK_MODEL_ID,
                mode="auto",
            )
            self.assertTrue(eph_res["skipped"])
            self.assertEqual(storage.list_memories(), [])

            once_res = await harness.extract_memories_for_turn(
                session_id=None,
                user_message="今天这一次请用英文帮我翻译一段话",
                assistant_reply="Sure",
                model=MOCK_MODEL_ID,
                mode="auto",
            )
            self.assertTrue(once_res["skipped"])
            self.assertEqual(storage.list_memories(), [])

            # Auto mode extracts user profile cleanly.
            auto_res = await harness.extract_memories_for_turn(
                session_id=None,
                user_message="我是园艺新手，以后请按季节整理养护建议",
                assistant_reply="没问题，我以后会按季节整理养护建议。",
                model=MOCK_MODEL_ID,
                mode="auto",
            )
            self.assertFalse(auto_res["skipped"])
            self.assertEqual(len(auto_res["applied"]), 1)
            self.assertEqual(auto_res["applied"][0]["op"], "add")
            self.assertEqual(auto_res["applied"][0]["memory"]["category"], "profile")
            self.assertEqual(auto_res["applied"][0]["memory"]["origin"], "auto")

            # Near-duplicate does not create a second redundant memory.
            dup_res = await harness.extract_memories_for_turn(
                session_id=None,
                user_message="我是园艺新手，以后请按季节整理养护建议",
                assistant_reply="好的",
                model=MOCK_MODEL_ID,
                mode="auto",
            )
            self.assertEqual(dup_res["applied"], [])
            self.assertEqual(len(storage.list_memories()), 1)

            # Opposing preference conflict updates existing memory (v1 -> v2) and preserves previous_content for revert!
            self.assertFalse(texts_conflict("用户是摄影小白", "用户希望用通俗的大白话沟通，避免专业术语"))
            self.assertTrue(texts_conflict("以后回答请尽量详细展开", "以后回答请尽量简洁，不要太详细"))
            pref_v1 = storage.create_memory("以后回答请尽量详细展开", category="preference", scope="global", origin="auto")
            conflict_res = await harness.extract_memories_for_turn(
                session_id=None,
                user_message="以后回答请尽量简洁一点",
                assistant_reply="好的，后续保持简洁。",
                model=MOCK_MODEL_ID,
                mode="auto",
            )
            self.assertEqual(len(conflict_res["applied"]), 1)
            self.assertEqual(conflict_res["applied"][0]["op"], "update")
            self.assertEqual(conflict_res["applied"][0]["memory"]["id"], pref_v1.id)
            self.assertEqual(conflict_res["applied"][0]["memory"]["version"], 2)
            self.assertEqual(conflict_res["applied"][0]["previous_content"], "以后回答请尽量详细展开")

            reverted = harness.revert_memory(pref_v1.id)
            self.assertIsNotNone(reverted)
            self.assertEqual(reverted.content, "以后回答请尽量详细展开")
            self.assertIsNone(reverted.previous_content)

            # Confirm mode stages pending candidates instead of writing directly.
            conf_res = await harness.extract_memories_for_turn(
                session_id=None,
                user_message="我正在做 Ecphory Harness项目",
                assistant_reply="太棒了！",
                model=MOCK_MODEL_ID,
                mode="confirm",
            )
            self.assertEqual(conf_res["applied"], [])
            self.assertEqual(len(conf_res["candidates"]), 1)
            cand_id = conf_res["candidates"][0]["id"]

            # Candidate persists across restart and accepts cleanly with custom edit.
            reopened = Storage(self.db_path)
            self.assertEqual(len(reopened.list_memory_candidates(status="pending")), 1)
            accepted = harness.accept_memory_candidate(
                cand_id,
                content="用户正在打造 Ecphory Harness项目",
                category="project",
                scope="项目",
            )
            self.assertEqual(accepted["op"], "add")
            self.assertEqual(reopened.list_memory_candidates(status="pending"), [])

            # Selective recall hits related project memory while excluding unrelated profile/food memories!
            storage.create_memory("我平时非常喜欢吃麻辣烫", category="fact", scope="饮食")
            plan = build_context(
                system_instruction="",
                history_messages=[],
                user_text="帮我规划一下 Ecphory Harness 下一步怎么做",
                memories=storage.list_memories(only_enabled=True),
                model_id=MOCK_MODEL_ID,
            )
            cited_cats = {m["category"] for m in plan.cited_memories}
            cited_contents = " ".join(m["content"] for m in plan.cited_memories)
            self.assertIn("project", cited_cats)
            self.assertNotIn("麻辣烫", cited_contents)
            self.assertNotIn("园艺", cited_contents)
            self.assertGreaterEqual(plan.excluded_memory_count, 2)

            # Gardening query recalls the gardening profile selectively.
            garden_plan = build_context(
                system_instruction="",
                history_messages=[],
                user_text="请给我按季节整理一份园艺养护计划",
                memories=storage.list_memories(only_enabled=True),
                model_id=MOCK_MODEL_ID,
            )
            self.assertIn("园艺", " ".join(m["content"] for m in garden_plan.cited_memories))

            # Running a normal turn records use_count on cited memories.
            ev_list = [
                ev
                async for ev in harness.run_stream(
                    HarnessRequest(model=MOCK_MODEL_ID, message="帮我规划一下 Ecphory的下一步")
                )
            ]
            done_ev = [e for e in ev_list if e.get("type") == "done"][-1]
            self.assertGreaterEqual(len(done_ev["cited_memories"]), 1)
            cited_id = done_ev["cited_memories"][0]["id"]
            refreshed_mem = storage.get_memory(cited_id)
            self.assertGreaterEqual(refreshed_mem.use_count, 1)
            self.assertIsNotNone(refreshed_mem.last_used_at)

            # Spoken deletion is a suggestion until explicitly accepted.
            forget_res = await harness.extract_memories_for_turn(
                session_id=None,
                user_message="请忘掉关于我喜欢吃麻辣烫的记忆",
                assistant_reply="好的，已经忘掉。",
                model=MOCK_MODEL_ID,
                mode="auto",
            )
            self.assertEqual(forget_res["applied"], [])
            self.assertEqual(forget_res["candidates"][0]["op"], "forget")
            self.assertTrue(any("麻辣烫" in m.content for m in storage.list_memories()))
            harness.accept_memory_candidate(forget_res["candidates"][0]["id"])
            self.assertFalse(any("麻辣烫" in m.content for m in storage.list_memories()))
        finally:
            await client.aclose()

        # 3. HTTP API roundtrip for Memory 2.0 endpoints.
        prev_data = os.environ.get("CE_DATA_DIR")
        prev_ws = os.environ.get("CE_WORKSPACE_DIR")
        os.environ["CE_DATA_DIR"] = str(self.data_dir)
        os.environ["CE_WORKSPACE_DIR"] = str(self.workspace_dir)
        try:
            with TestClient(app, base_url="http://127.0.0.1:8765") as http_client:
                token = http_client.get("/").headers["X-CE-Token"]
                headers = {"X-CE-Token": token}

                boot = http_client.get("/api/bootstrap", headers=headers).raise_for_status().json()
                self.assertIn("memory_candidates", boot)

                prof = http_client.post(
                    "/api/memories",
                    headers=headers,
                    json={"content": "用户平时用 Windows 电脑", "category": "profile", "scope": "global"},
                ).raise_for_status().json()
                self.assertEqual(prof["category"], "profile")

                ext = http_client.post(
                    "/api/memories/extract",
                    headers=headers,
                    json={
                        "user_message": "请记住：以后写周报要分三点总结",
                        "assistant_reply": "好的",
                        "model": MOCK_MODEL_ID,
                        "mode": "confirm",
                    },
                ).raise_for_status().json()
                self.assertEqual(len(ext["candidates"]), 1)
                cid = ext["candidates"][0]["id"]

                cands = http_client.get("/api/memory-candidates", headers=headers).raise_for_status().json()
                self.assertTrue(any(c["id"] == cid for c in cands))

                http_client.post(f"/api/memory-candidates/{cid}/dismiss", headers=headers).raise_for_status()
                cands_after = http_client.get("/api/memory-candidates", headers=headers).raise_for_status().json()
                self.assertFalse(any(c["id"] == cid for c in cands_after))
        finally:
            for k, v in (("CE_DATA_DIR", prev_data), ("CE_WORKSPACE_DIR", prev_ws)):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_fresh_install_has_no_project_or_seed_files(self):
        data = self.data_dir / "fresh"
        ws = data / "workspace"
        project = data / "example"
        project.mkdir(parents=True)
        with patch.dict(os.environ, CE_DATA_DIR=str(data), CE_WORKSPACE_DIR=str(ws), CE_SAFE_MODE="0"):
            os.environ.pop("CE_SEED_WORKSPACE", None)
            with TestClient(app) as client:
                client.headers["X-CE-Token"] = client.get("/").headers["X-CE-Token"]
                first = client.get("/api/workspace").raise_for_status().json()
                self.assertTrue(first["is_default_workspace"])
                self.assertEqual(first["files"], [])
                self.assertEqual(list(ws.iterdir()), [])
                selected = client.post("/api/workspace", json={"workspace_dir": str(project)})
                self.assertFalse(selected.raise_for_status().json()["is_default_workspace"])

    def test_security_hardening_and_safe_mode_isolation(self):
        # 1. Deleting a session also cleans up pending memory candidates from that session.
        storage = Storage(self.db_path)
        sess = storage.create_session("隐私清理测试", trust_zone="mock")
        cand = storage.create_memory_candidate(
            content="仅在此会话提炼的待确认信息",
            source_session_id=sess.id,
        )
        self.assertEqual(len(storage.list_memory_candidates(status="pending")), 1)
        storage.delete_session(sess.id, purge_disk=True)
        self.assertEqual(storage.list_memory_candidates(status="pending"), [])
        self.assertIsNone(storage.get_memory_candidate(cand.id))

        # 2. HTTP security headers, legacy endpoint token enforcement, protected DB/home dir guard & Safe Mode lock.
        prev_env = {k: os.environ.get(k) for k in ("CE_DATA_DIR", "CE_WORKSPACE_DIR", "CE_SAFE_MODE", "CE_MOCK_DELAY_S")}
        os.environ["CE_DATA_DIR"] = str(self.data_dir)
        os.environ["CE_WORKSPACE_DIR"] = str(self.workspace_dir)
        os.environ["CE_SAFE_MODE"] = "0"
        os.environ["CE_MOCK_DELAY_S"] = "0.001"
        try:
            with TestClient(app, base_url="http://127.0.0.1:8765") as client:
                # Legacy /api/models and /api/chat now require X-CE-Token!
                self.assertEqual(client.get("/api/models").status_code, 403)
                self.assertEqual(
                    client.post("/api/chat", json={"model": MOCK_MODEL_ID, "messages": [{"role": "user", "content": "hi"}]}).status_code,
                    403,
                )

                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertIn("connect-src 'self'", home.headers.get("content-security-policy", ""))
                self.assertEqual(home.headers.get("x-content-type-options"), "nosniff")
                self.assertEqual(home.headers.get("x-frame-options"), "DENY")
                headers = {"X-CE-Token": home.headers["X-CE-Token"]}

                boot = client.get("/api/bootstrap", headers=headers).raise_for_status().json()
                self.assertFalse(boot["safe_mode"])

                # Cannot set workspace to the assistant's own DB directory (data_dir) or OS user home root.
                bad_db_dir = client.post("/api/workspace", headers=headers, json={"workspace_dir": str(self.data_dir)})
                self.assertEqual(bad_db_dir.status_code, 400)
                bad_home = client.post("/api/workspace", headers=headers, json={"workspace_dir": str(Path.home())})
                self.assertEqual(bad_home.status_code, 400)

            # 3. Safe Mode locks workspace switching completely and exposes safe_mode=True.
            os.environ["CE_SAFE_MODE"] = "1"
            other_dir = self.data_dir / "other_folder"
            other_dir.mkdir(exist_ok=True)
            with TestClient(app, base_url="http://127.0.0.1:8766") as safe_client:
                shome = safe_client.get("/")
                sheaders = {"X-CE-Token": shome.headers["X-CE-Token"]}
                sboot = safe_client.get("/api/bootstrap", headers=sheaders).raise_for_status().json()
                self.assertTrue(sboot["safe_mode"])

                locked = safe_client.post("/api/workspace", headers=sheaders, json={"workspace_dir": str(other_dir)})
                self.assertEqual(locked.status_code, 400)
                self.assertIn("安全隔离模式", locked.json()["detail"])
        finally:
            for k, v in prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
