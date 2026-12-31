import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from apps.assistant.api import app
from christmas_eve.compaction import CompactionPolicyConfig
from christmas_eve.context import build_context
from christmas_eve.harness import AgentHarness, HarnessRequest
from christmas_eve.ollama import MOCK_MODEL_ID, MockModel, Ollama
from christmas_eve.storage import Storage
from christmas_eve.tools import create_default_registry


class LosslessCompactionTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.db_path = self.data_dir / "assistant.db"
        self.workspace_dir = self.data_dir / "workspace"
        self.drafts_dir = self.data_dir / "drafts"
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self._tmp.cleanup()

    def _make_harness(
        self,
        *,
        transport=None,
        compaction_config: CompactionPolicyConfig | None = None,
    ) -> tuple[httpx.AsyncClient, Storage, AgentHarness]:
        def fail_handler(req):
            raise httpx.ConnectError("Offline", request=req)

        client = httpx.AsyncClient(
            transport=transport or httpx.MockTransport(fail_handler),
            base_url="http://127.0.0.1:11434",
        )
        storage = Storage(self.db_path)
        harness = AgentHarness(
            storage=storage,
            ollama=Ollama(client),
            mock_model=MockModel(chunk_delay_s=0.001),
            tools=create_default_registry(self.workspace_dir, self.drafts_dir),
            default_workspace=self.workspace_dir,
            compaction_config=compaction_config,
        )
        return client, storage, harness

    def _seed_messages(self, storage: Storage, session_id: str, count: int) -> list[dict]:
        """Create `count` distinct messages, each >120 chars with unique marker & metadata."""
        snapshot = []
        for idx in range(count):
            role = "user" if idx % 2 == 0 else "assistant"
            uid = f"UNIQ_{idx:04d}"
            body = (
                f"[{uid}] 第 {idx + 1} 条消息：这是用于验证无损对话压缩的长文本记录，"
                f"包含关键编号 {uid}、预算金额 {1000 + idx * 17} 元、日期 2026-05-{(idx % 28) + 1:02d}，"
                f"以及必须完整保留在数据库中的详细业务说明与上下文背景内容。"
                + ("扩展详情段落内容用于超过一百二十字校验。" * 3)
            )
            self.assertGreater(len(body), 120)
            meta = {"seq": idx, "tag": uid, "attachments": [{"name": f"doc_{idx}.txt"}]} if idx % 10 == 0 else {"seq": idx}
            rec = storage.add_message(
                session_id,
                role,
                body,
                model=MOCK_MODEL_ID,
                execution_location="本机离线模拟模式",
                metadata=meta,
            )
            snapshot.append(
                {
                    "id": rec.id,
                    "role": rec.role,
                    "content": rec.content,
                    "created_at": rec.created_at,
                    "metadata": rec.metadata,
                }
            )
        return snapshot

    def _assert_originals_identical(self, storage: Storage, session_id: str, expected: list[dict]) -> None:
        actual = storage.list_messages(session_id)
        self.assertEqual(len(actual), len(expected))
        for got, exp in zip(actual, expected):
            self.assertEqual(got.id, exp["id"])
            self.assertEqual(got.role, exp["role"])
            self.assertEqual(got.content, exp["content"])
            self.assertEqual(got.created_at, exp["created_at"])
            self.assertEqual(got.metadata, exp["metadata"])

    async def test_lossless_preservation_30_100_500_messages_and_restart(self):
        client, storage, harness = self._make_harness()
        try:
            for count in (30, 100, 500):
                sess = storage.create_session(f"压测-{count}", trust_zone="mock", model=MOCK_MODEL_ID)
                expected = self._seed_messages(storage, sess.id, count)

                res = await harness.compact_session(sess.id, keep_tail=6)
                self.assertEqual(res["compacted"], count - 6)
                self.assertEqual(res["total_messages"], count)
                self._assert_originals_identical(storage, sess.id, expected)

                comps = storage.list_compactions(sess.id, only_active=True)
                self.assertEqual(len(comps), 1)
                self.assertEqual(comps[0].covered_count, count - 6)
                self.assertEqual(comps[0].start_message_id, expected[0]["id"])
                self.assertEqual(comps[0].end_message_id, expected[count - 7]["id"])
                self.assertEqual(comps[0].covered_message_ids, [m["id"] for m in expected[: count - 6]])
                self.assertGreater(comps[0].saved_tokens_est, 0)

            # Reopen fresh Storage (simulating full process restart) and verify all originals remain intact.
            reopened = Storage(self.db_path)
            sessions = reopened.list_sessions(limit=20)
            self.assertEqual(len(sessions), 3)
            counts = sorted(len(reopened.list_messages(s.id)) for s in sessions)
            self.assertEqual(counts, [30, 100, 500])
        finally:
            await client.aclose()

    async def test_incremental_multi_round_compaction_and_rollup_no_overlap_no_gap(self):
        client, storage, harness = self._make_harness(
            compaction_config=CompactionPolicyConfig(max_active_summaries_before_rollup=3)
        )
        try:
            sess = storage.create_session("增量多轮压缩", trust_zone="mock", model=MOCK_MODEL_ID)
            all_expected = []

            # Round 1: 50 messages -> compact 44, keep 6
            all_expected.extend(self._seed_messages(storage, sess.id, 50))
            r1 = await harness.compact_session(sess.id, keep_tail=6)
            self.assertEqual(r1["compacted"], 44)

            # Round 2: +50 messages (total 100) -> compact next 50, keep 6
            all_expected.extend(self._seed_messages(storage, sess.id, 50))
            r2 = await harness.compact_session(sess.id, keep_tail=6)
            self.assertEqual(r2["compacted"], 50)

            # Round 3: +50 messages (total 150) -> compact next 50, keep 6
            all_expected.extend(self._seed_messages(storage, sess.id, 50))
            r3 = await harness.compact_session(sess.id, keep_tail=6)
            self.assertEqual(r3["compacted"], 50)

            # Verify no overlap and no gap across active summaries!
            active = storage.list_compactions(sess.id, only_active=True)
            covered_sequence = []
            for c in active:
                covered_sequence.extend(c.covered_message_ids)
            self.assertEqual(len(covered_sequence), len(set(covered_sequence)), "摘要覆盖范围不得重复")
            self.assertEqual(covered_sequence, [m["id"] for m in all_expected[:144]], "摘要覆盖范围不得遗漏")

            # Round 4: +20 messages -> triggers rollup (>3 active summaries), still preserving full original IDs!
            all_expected.extend(self._seed_messages(storage, sess.id, 20))
            r4 = await harness.compact_session(sess.id, keep_tail=6)
            self.assertIsNotNone(r4["rolled_up"])
            active_after_rollup = storage.list_compactions(sess.id, only_active=True)
            self.assertLessEqual(len(active_after_rollup), 2)
            rolled_sequence = []
            for c in active_after_rollup:
                rolled_sequence.extend(c.covered_message_ids)
            self.assertEqual(len(rolled_sequence), len(set(rolled_sequence)))
            self.assertEqual(rolled_sequence, [m["id"] for m in all_expected[:164]])

            # Every single one of the 170 original messages is 100% untouched!
            self._assert_originals_identical(storage, sess.id, all_expected)
        finally:
            await client.aclose()

    async def test_compaction_reduces_input_tokens_and_viewing_originals_does_not_inflate_context(self):
        client, storage, harness = self._make_harness()
        try:
            sess = storage.create_session("Token 节省验证", trust_zone="mock", model=MOCK_MODEL_ID)
            self._seed_messages(storage, sess.id, 40)
            history = storage.list_messages(sess.id)

            plan_before = build_context(
                system_instruction="保持简洁",
                history_messages=history,
                user_text="请总结目前进展",
                memories=[],
                compactions=[],
                num_ctx=16384,
                reserve_output_tokens=1024,
            )

            res = await harness.compact_session(sess.id, keep_tail=4)
            self.assertEqual(res["compacted"], 36)
            active_comps = storage.list_compactions(sess.id, only_active=True)

            # Simulating UI "Expand Original": reading all 40 messages from DB!
            full_originals_for_ui = storage.list_messages(sess.id)
            self.assertEqual(len(full_originals_for_ui), 40)

            plan_after = build_context(
                system_instruction="保持简洁",
                history_messages=full_originals_for_ui,
                user_text="请总结目前进展",
                memories=[],
                compactions=active_comps,
                num_ctx=16384,
                reserve_output_tokens=1024,
            )

            self.assertLess(plan_after.estimated_input_tokens, plan_before.estimated_input_tokens)
            self.assertGreater(plan_after.compaction_saved_tokens_est, 0)
            self.assertEqual(plan_after.compacted_message_count, 36)
            # Only system + 2 compaction handover turns + 4 recent uncovered turns + current user turn = 8 messages!
            self.assertEqual(len(plan_after.messages), 8)
            non_summary_blob = "\n".join(
                str(m.get("content", ""))
                for m in plan_after.messages
                if "<compacted_conversation_history>" not in str(m.get("content", ""))
            )
            self.assertNotIn("UNIQ_0014", non_summary_blob)
            # Recent uncovered tail IS present verbatim!
            self.assertIn("UNIQ_0039", non_summary_blob)
        finally:
            await client.aclose()

    async def test_invalidation_on_edit_delete_rewind_memory_purge_and_notebook_delete(self):
        client, storage, harness = self._make_harness()
        try:
            # 1. Edit message invalidates covering compaction
            s1 = storage.create_session("编辑失效", trust_zone="mock", model=MOCK_MODEL_ID)
            m1 = self._seed_messages(storage, s1.id, 12)
            await harness.compact_session(s1.id, keep_tail=4)
            self.assertEqual(len(storage.list_compactions(s1.id, only_active=True)), 1)
            harness.edit_session_message(s1.id, m1[2]["id"], "修改后的新内容")
            self.assertEqual(len(storage.list_compactions(s1.id, only_active=True)), 0)
            self.assertEqual(storage.list_compactions(s1.id)[0].status, "invalidated")

            # 2. Rewind invalidates covering compaction
            s2 = storage.create_session("回退失效", trust_zone="mock", model=MOCK_MODEL_ID)
            m2 = self._seed_messages(storage, s2.id, 12)
            await harness.compact_session(s2.id, keep_tail=4)
            harness.rewind_session(s2.id, m2[4]["id"], inclusive=False)
            self.assertEqual(len(storage.list_compactions(s2.id, only_active=True)), 0)
            self.assertEqual(len(storage.list_messages(s2.id)), 5)

            # 3. Deleting a long-term memory scrubs its text from compaction summaries & invalidates it!
            mem = storage.create_memory("我的秘密暗号是 SECRET_CANARY_7788", category="fact", scope="测试")
            s3 = storage.create_session("记忆删除联动", trust_zone="mock", model=MOCK_MODEL_ID)
            for idx in range(10):
                storage.add_message(
                    s3.id,
                    "user" if idx % 2 == 0 else "assistant",
                    f"记录 {idx}：请注意我的秘密暗号是 SECRET_CANARY_7788，务必记住。" + ("补充背景。" * 25),
                )
            await harness.compact_session(s3.id, keep_tail=4)
            comp_before = storage.list_compactions(s3.id, only_active=True)[0]
            self.assertIn("SECRET_CANARY_7788", comp_before.summary_text)

            storage.delete_memory(mem.id, purge_disk=True)
            comps_after = storage.list_compactions(s3.id)
            self.assertEqual(comps_after[0].status, "invalidated")
            self.assertNotIn("SECRET_CANARY_7788", comps_after[0].summary_text)
            self.assertNotIn("SECRET_CANARY_7788", json.dumps(comps_after[0].structured, ensure_ascii=False))

            # 4. Deleting a notebook source or notebook invalidates linked session compactions
            nb = storage.create_notebook("测试笔记本")
            src = storage.add_notebook_source(nb.id, title="资料A", content="项目资料内容")
            s4 = storage.create_session("笔记本联动", trust_zone="mock", model=MOCK_MODEL_ID, notebook_id=nb.id)
            self._seed_messages(storage, s4.id, 12)
            await harness.compact_session(s4.id, keep_tail=4)
            self.assertEqual(len(storage.list_compactions(s4.id, only_active=True)), 1)
            storage.delete_notebook_source(src.id)
            self.assertEqual(len(storage.list_compactions(s4.id, only_active=True)), 0)
        finally:
            await client.aclose()

    async def test_failure_disconnect_cancel_preserves_originals_and_prior_summary(self):
        # Simulate Ollama failing with network disconnect on /api/chat
        def disconnect_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "qwen-test:latest", "capabilities": ["completion"]}]})
            raise httpx.ConnectError("Ollama disconnected mid-summary", request=req)

        client, storage, harness = self._make_harness(transport=httpx.MockTransport(disconnect_handler))
        try:
            sess = storage.create_session("断连保护", trust_zone="local", model="qwen-test:latest")
            expected = self._seed_messages(storage, sess.id, 14)

            # Seed an existing valid summary covering first 6 messages
            valid_prior = storage.create_compaction(
                session_id=sess.id,
                summary_text="先前有效摘要",
                structured={"task_goal": "先前有效目标"},
                covered_message_ids=[m["id"] for m in expected[:6]],
                start_message_id=expected[0]["id"],
                end_message_id=expected[5]["id"],
                model="qwen-test:latest",
            )

            with self.assertRaises(Exception):
                await harness.compact_session(sess.id, keep_tail=4, model="qwen-test:latest")

            # Originals 100% untouched AND prior valid summary still active & unmodified!
            self._assert_originals_identical(storage, sess.id, expected)
            active = storage.list_compactions(sess.id, only_active=True)
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0].id, valid_prior.id)
            self.assertEqual(active[0].summary_text, "先前有效摘要")
        finally:
            await client.aclose()

    async def test_ephemeral_isolation_and_preemption_during_rapid_followup(self):
        client, storage, harness = self._make_harness(
            compaction_config=CompactionPolicyConfig(auto_debounce_ms=400, auto_cooldown_seconds=0)
        )
        try:
            # 1. Ephemeral session never writes to SQLite compactions
            eph = harness.ephemeral.create(trust_zone="mock", model=MOCK_MODEL_ID)
            for idx in range(10):
                harness.ephemeral.add_message(eph.id, "user" if idx % 2 == 0 else "assistant", f"临时消息 {idx}")
            with self.assertRaises(ValueError):
                await harness.compact_session(eph.id)
            bg_eph = await harness.run_background_compaction(session_id=eph.id, model=MOCK_MODEL_ID, debounce_ms=0)
            self.assertEqual(bg_eph["status"], "skipped")
            self.assertEqual(storage.list_compactions(eph.id), [])

            # 2. Rapid follow-up main chat preempts background auto-compaction immediately!
            sess = storage.create_session("抢占验证", trust_zone="mock", model=MOCK_MODEL_ID)
            self._seed_messages(storage, sess.id, 16)

            bg_task = asyncio.create_task(
                harness.run_background_compaction(session_id=sess.id, model=MOCK_MODEL_ID, debounce_ms=500)
            )
            await asyncio.sleep(0.05)

            events = [
                ev
                async for ev in harness.run_stream(
                    HarnessRequest(
                        session_id=sess.id,
                        model=MOCK_MODEL_ID,
                        message="快速追问：马上回答我当前状态！",
                    )
                )
            ]
            done = [e for e in events if e.get("type") == "done"][-1]
            self.assertEqual(done["status"], "completed")

            bg_res = await bg_task
            self.assertEqual(bg_res["status"], "preempted_deferred")
        finally:
            if harness._idle_resume_task and not harness._idle_resume_task.done():
                harness._idle_resume_task.cancel()
            await client.aclose()

    def test_compaction_api_endpoints_and_delete_keeps_originals(self):
        with patch.dict(
            os.environ,
            {
                "CE_DATA_DIR": str(self.data_dir),
                "CE_WORKSPACE_DIR": str(self.workspace_dir),
                "CE_MOCK_DELAY_S": "0.001",
            },
        ):
            with TestClient(app) as client:
                home = client.get("/")
                token = home.headers["X-CE-Token"]
                headers = {"X-CE-Token": token}

                s = client.post("/api/sessions", json={"title": "API测试", "trust_zone": "mock", "model": MOCK_MODEL_ID}, headers=headers).json()
                sid = s["id"]
                self._seed_messages(app.state.storage, sid, 12)

                # Compact
                r = client.post(f"/api/sessions/{sid}/compact", json={"keep_tail": 4}, headers=headers)
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertEqual(body["compacted"], 8)
                cid = body["compaction"]["id"]

                # Get session returns all 12 originals + 1 compaction
                got = client.get(f"/api/sessions/{sid}", headers=headers).json()
                self.assertEqual(len(got["messages"]), 12)
                self.assertEqual(len(got["compactions"]), 1)

                # Regenerate creates v2 and supersedes v1
                regen = client.post(f"/api/sessions/{sid}/compactions/{cid}/regenerate", json={}, headers=headers)
                self.assertEqual(regen.status_code, 200)
                cid2 = regen.json()["compaction"]["id"]
                self.assertEqual(regen.json()["compaction"]["version"], 2)

                # Revert marks v2 reverted without touching originals
                rev = client.post(f"/api/sessions/{sid}/compactions/{cid2}/revert", headers=headers)
                self.assertEqual(rev.status_code, 200)
                self.assertEqual(rev.json()["compaction"]["status"], "reverted")

                # Delete summary keeps all 12 original messages intact!
                dele = client.delete(f"/api/sessions/{sid}/compactions/{cid2}", headers=headers)
                self.assertEqual(dele.status_code, 200)
                self.assertEqual(len(app.state.storage.list_messages(sid)), 12)

    async def test_issue1_ultra_long_message_segmentation_zero_truncation_and_on_demand_recall(self):
        from christmas_eve.compaction import (
            search_session_history_messages,
            segment_messages_for_summarizer,
        )

        client, storage, harness = self._make_harness()
        try:
            sess = storage.create_session("超长单条消息验证", trust_zone="mock", model=MOCK_MODEL_ID)
            other_sess = storage.create_session("其他无关会话", trust_zone="mock", model=MOCK_MODEL_ID)
            storage.add_message(other_sess.id, "user", "跨会话机密：预算上限 999999 元，场地牡丹厅。")

            # >12,000-char single message with distinct facts in HEAD, MIDDLE, and TAIL
            filler_para = "这是项目推进过程中的常规背景说明与背景补充材料，用来测试超长消息不会静默截断。" * 6
            head = "【项目启动】活动代号「海鸥Q742」，请严格记录本活动所有关键参数。\n\n"
            mid = "\n\n【中期核对】中段核验编号 MID-4820，现场签到负责人确定为林工。\n\n"
            tail = "\n\n【最终限制】经财务审批，本次活动最终预算上限 83591 元，活动场地正式确定为「梅花厅」。"
            ultra_long = head + ("\n\n".join([filler_para] * 24)) + mid + ("\n\n".join([filler_para] * 24)) + tail
            self.assertGreater(len(ultra_long), 11_000)

            m_long = storage.add_message(sess.id, "user", ultra_long, model=MOCK_MODEL_ID)
            m_ack = storage.add_message(
                sess.id,
                "assistant",
                "已收到完整的活动方案说明，我已记下所有背景资料，接下来可以继续细化执行安排。" + ("补充说明。" * 25),
                model=MOCK_MODEL_ID,
            )
            # Add 6 recent messages so the ultra-long message is compacted while recent stay verbatim
            self._seed_messages(storage, sess.id, 6)

            # 1. Verify natural-boundary segmentation covers HEAD, MIDDLE, and TAIL with ZERO truncation!
            chunks = segment_messages_for_summarizer([m_long, m_ack], input_token_budget=1400)
            segs = [s for ch in chunks for s in ch]
            self.assertGreaterEqual(len(segs), 6)
            joined_segs = "\n".join(s["text"] for s in segs)
            self.assertIn("海鸥Q742", joined_segs)
            self.assertIn("MID-4820", joined_segs)
            self.assertIn("83591", joined_segs)
            self.assertIn("梅花厅", joined_segs)

            # 2. Compact and verify original >11,000-char message is 100% preserved and tail entities appear in summary!
            res = await harness.compact_session(sess.id, keep_tail=6)
            self.assertEqual(res["compacted"], 2)
            all_after = storage.list_messages(sess.id)
            self.assertEqual(all_after[0].content, ultra_long)
            comp = storage.list_compactions(sess.id, only_active=True)[0]
            self.assertIn("海鸥Q742", comp.summary_text)
            self.assertIn("83591", comp.summary_text)
            self.assertIn("梅花厅", comp.summary_text)

            # 3. CPU-only on-demand original history recall: keyword + range + around + strict session isolation
            hit = search_session_history_messages(storage.list_messages(sess.id), query="预算 梅花厅")
            self.assertGreaterEqual(hit["match_count"], 1)
            self.assertEqual(hit["matches"][0]["message_id"], m_long.id)
            self.assertIn("83591", hit["matches"][0]["excerpt"])
            self.assertIn("梅花厅", hit["matches"][0]["excerpt"])
            # Must NEVER leak messages from other_sess!
            iso = search_session_history_messages(storage.list_messages(sess.id), query="牡丹厅 999999")
            self.assertEqual(iso["match_count"], 0)

            rng = search_session_history_messages(storage.list_messages(sess.id), mode="range", start_turn=1, end_turn=2)
            self.assertEqual(rng["match_count"], 2)
            self.assertEqual(rng["matches"][0]["message_id"], m_long.id)

            # 4. Non-tool fallback recall activates on history recall question, stays 0 on ordinary chit-chat!
            plan_recall = build_context(
                system_instruction="保持简洁",
                history_messages=all_after,
                user_text="我之前说的预算上限是多少？活动场地定在哪里？",
                memories=[],
                compactions=[comp],
                num_ctx=8192,
                allow_fallback_history_recall=True,
            )
            self.assertTrue(plan_recall.history_recall_used)
            recalled_blob = "\n".join(str(m.get("content", "")) for m in plan_recall.messages)
            self.assertIn("<recalled_original_history", recalled_blob)
            self.assertIn("83591", recalled_blob)

            plan_chat = build_context(
                system_instruction="保持简洁",
                history_messages=all_after,
                user_text="今天天气真好，给我讲个冷笑话吧",
                memories=[],
                compactions=[comp],
                num_ctx=8192,
                allow_fallback_history_recall=True,
            )
            self.assertFalse(plan_chat.history_recall_used)

            # 5. Deleted message is immediately invisible to history recall!
            storage.delete_message(m_long.id)
            after_del = search_session_history_messages(storage.list_messages(sess.id), query="83591 梅花厅")
            self.assertEqual(after_del["match_count"], 0)
        finally:
            await client.aclose()

    async def test_issue2_concurrent_delete_and_edit_during_compaction_aborts_atomically(self):
        from christmas_eve.storage import CompactionStaleError

        storage_holder: dict[str, object] = {}

        def racing_ollama_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "qwen-race:latest", "capabilities": ["completion"]}]})
            if req.url.path == "/api/chat":
                # Simulate user deleting or editing a message WHILE summarization is running!
                action = storage_holder.get("action")
                st: Storage = storage_holder["storage"]  # type: ignore[assignment]
                sid: str = storage_holder["session_id"]  # type: ignore[assignment]
                mid: str = storage_holder["target_msg_id"]  # type: ignore[assignment]
                if action == "delete":
                    st.delete_message(mid)
                    storage_holder["action"] = None
                elif action == "edit":
                    st.update_message_content(mid, "用户并发修改后的最新需求内容。")
                    storage_holder["action"] = None
                fake_json = json.dumps(
                    {
                        "task_goal": "测试并发整理",
                        "confirmed_facts": ["包含已被删除的秘密 CONCURRENT_DELETED_SECRET_9911"],
                        "key_entities": ["CONCURRENT_DELETED_SECRET_9911"],
                    },
                    ensure_ascii=False,
                )
                return httpx.Response(
                    200,
                    json={
                        "message": {"role": "assistant", "content": fake_json},
                        "done": True,
                        "prompt_eval_count": 300,
                        "eval_count": 40,
                    },
                )
            return httpx.Response(404)

        client, storage, harness = self._make_harness(transport=httpx.MockTransport(racing_ollama_handler))
        try:
            sess = storage.create_session("并发竞态保护", trust_zone="local", model="qwen-race:latest")
            msgs = self._seed_messages(storage, sess.id, 12)
            # Inject secret marker into message #2
            storage.update_message_content(
                msgs[2]["id"],
                "这是敏感记录 CONCURRENT_DELETED_SECRET_9911，随后会在整理期间被用户删除。" + ("扩展内容。" * 25),
            )

            # 1. Delete mid-compaction -> MUST abort atomically with aborted_stale=True!
            storage_holder.update({"storage": storage, "session_id": sess.id, "target_msg_id": msgs[2]["id"], "action": "delete"})
            race_res = await harness.compact_session(sess.id, keep_tail=4, model="qwen-race:latest")
            self.assertTrue(race_res.get("aborted_stale"), "整理期间删除消息必须触发原子版本校验中止")
            self.assertEqual(race_res["compacted"], 0)

            # Zero active compactions created & deleted secret NEVER enters next context!
            self.assertEqual(storage.list_compactions(sess.id, only_active=True), [])
            plan = build_context(
                system_instruction="保持简洁",
                history_messages=storage.list_messages(sess.id),
                user_text="复述之前内容",
                memories=[],
                compactions=storage.list_compactions(sess.id, only_active=True),
                num_ctx=8192,
            )
            ctx_blob = "\n".join(str(m.get("content", "")) for m in plan.messages)
            self.assertNotIn("CONCURRENT_DELETED_SECRET_9911", ctx_blob)

            # 2. Succeed cleanly without race, then edit concurrently during regenerate_compaction -> MUST abort!
            ok_res = await harness.compact_session(sess.id, keep_tail=4, model="qwen-race:latest")
            cid = ok_res["compaction"]["id"]
            storage_holder.update({"action": "edit", "target_msg_id": msgs[0]["id"]})
            with self.assertRaises(CompactionStaleError):
                await harness.regenerate_compaction(sess.id, cid, model="qwen-race:latest")
            # Original edit also invalidated the stale v1 summary, so zero stale active summaries remain!
            self.assertEqual(storage.list_compactions(sess.id, only_active=True), [])
        finally:
            await client.aclose()

    async def test_issue3_100_messages_repeated_compact_revert_recompact_contiguous_chronological_order(self):
        client, storage, harness = self._make_harness(
            compaction_config=CompactionPolicyConfig(max_active_summaries_before_rollup=10)
        )
        try:
            sess = storage.create_session("顺序与连续区间验证", trust_zone="mock", model=MOCK_MODEL_ID)
            all_expected: list[dict] = []

            # Build 3 contiguous ranges across 100 messages: ~34 + 33 + 33
            all_expected.extend(self._seed_messages(storage, sess.id, 34))
            await harness.compact_session(sess.id, keep_tail=4)  # Summary A: 0..29
            all_expected.extend(self._seed_messages(storage, sess.id, 33))
            await harness.compact_session(sess.id, keep_tail=4)  # Summary B: 30..62
            all_expected.extend(self._seed_messages(storage, sess.id, 33))
            await harness.compact_session(sess.id, keep_tail=4)  # Summary C: 63..95

            comps_before = storage.list_compactions(sess.id, only_active=True)
            self.assertEqual(len(comps_before), 3)

            # Revert the MIDDLE summary (Summary B: 30..62)!
            harness.revert_compaction(sess.id, comps_before[1].id)

            # Verify build_context emits [Summary A, Raw(30..62), Summary C, Raw(96..99)] in EXACT chronological order!
            all_msgs = storage.list_messages(sess.id)
            id_to_idx = {m.id: i for i, m in enumerate(all_msgs)}
            active_mid_reverted = storage.list_compactions(sess.id, only_active=True)
            self.assertEqual(len(active_mid_reverted), 2)

            plan_gap = build_context(
                system_instruction="保持简洁",
                history_messages=all_msgs,
                user_text="确认时间顺序",
                memories=[],
                compactions=active_mid_reverted,
                num_ctx=32768,
            )
            # Extract exact chronological positions from injected context messages:
            content_to_indices: dict[str, list[int]] = {}
            for i, m in enumerate(all_msgs):
                content_to_indices.setdefault(m.content, []).append(i)
            comp_a_start = id_to_idx[comps_before[0].start_message_id]
            comp_c_start = id_to_idx[comps_before[2].start_message_id]
            timeline_positions: list[int] = []
            for m in plan_gap.messages[1:-1]:  # skip system and current user
                c = str(m.get("content", ""))
                if comps_before[0].id in c:
                    timeline_positions.append(comp_a_start)
                elif comps_before[2].id in c:
                    timeline_positions.append(comp_c_start)
                elif c in content_to_indices:
                    # Pick the first index not covered by active summaries and >= previous timeline position
                    covered_set = set(comps_before[0].covered_message_ids) | set(comps_before[2].covered_message_ids)
                    cand_idxs = [i for i in content_to_indices[c] if all_msgs[i].id not in covered_set]
                    prev_pos = timeline_positions[-1] if timeline_positions else -1
                    picked = next((i for i in cand_idxs if i > prev_pos), cand_idxs[0])
                    timeline_positions.append(picked)
            self.assertEqual(timeline_positions, sorted(timeline_positions), "上下文历史片段必须严格按原始时间顺序排列")
            self.assertIn(comp_a_start, timeline_positions)
            self.assertIn(comp_c_start, timeline_positions)
            self.assertTrue(
                any(comp_a_start < p < comp_c_start for p in timeline_positions),
                "撤销中间摘要后，中间原文必须位于两段摘要之间",
            )

            # Add +12 messages and re-compact -> middle uncovered run AND new tail run MUST become separate contiguous summaries!
            all_expected.extend(self._seed_messages(storage, sess.id, 12))
            await harness.compact_session(sess.id, keep_tail=4)

            all_msgs2 = storage.list_messages(sess.id)
            id_to_idx2 = {m.id: i for i, m in enumerate(all_msgs2)}
            active_final = storage.list_compactions(sess.id, only_active=True)
            seen_indices: list[int] = []
            for comp in active_final:
                idxs = [id_to_idx2[mid] for mid in comp.covered_message_ids]
                # Every single summary MUST be strictly contiguous (step == 1, no jumping over another summary!)
                self.assertEqual(idxs, list(range(idxs[0], idxs[0] + len(idxs))), f"摘要 {comp.id} 不得跨区间拼接")
                seen_indices.extend(idxs)
            # Combined covered indices across active summaries are strictly ordered, unique, with zero gaps!
            self.assertEqual(seen_indices, list(range(0, len(all_msgs2) - 4)))
            self._assert_originals_identical(storage, sess.id, all_expected)
        finally:
            await client.aclose()

    async def test_issue4_net_token_savings_guard_pre_trim_trigger_and_recent_turn_protection(self):
        client, storage, harness = self._make_harness()
        try:
            # 1. Tiny messages where summary + XML wrapper >= original tokens -> MUST skip & explain (never enlarge context!)
            s_tiny = storage.create_session("短对话防膨大", trust_zone="mock", model=MOCK_MODEL_ID)
            for i in range(10):
                storage.add_message(s_tiny.id, "user" if i % 2 == 0 else "assistant", f"短消息 {i}")
            tiny_res = await harness.compact_session(s_tiny.id, keep_tail=4)
            self.assertTrue(tiny_res.get("skipped_no_savings"))
            self.assertEqual(tiny_res["compacted"], 0)
            self.assertEqual(storage.list_compactions(s_tiny.id, only_active=True), [])

            # 2. Long session with tight num_ctx where >=14 history messages are trimmed -> pre-trim demand ratio MUST trigger 'guard',
            #    and trimmed messages MUST NOT be falsely reported as compaction savings!
            s_long = storage.create_session("裁剪前需求评估", trust_zone="mock", model=MOCK_MODEL_ID)
            self._seed_messages(storage, s_long.id, 34)
            long_history = storage.list_messages(s_long.id)
            plan_trimmed = build_context(
                system_instruction="保持简洁",
                history_messages=long_history,
                user_text="继续刚才的工作",
                memories=[],
                compactions=[],
                num_ctx=4096,
                reserve_output_tokens=1024,
            )
            self.assertGreaterEqual(plan_trimmed.trimmed_messages, 14)
            self.assertGreater(plan_trimmed.pre_trim_budget_ratio, 1.0)
            self.assertEqual(plan_trimmed.recommended_compaction_action, "guard")
            self.assertEqual(plan_trimmed.compaction_saved_tokens_est, 0, "普通裁剪绝不能伪装成压缩节省量")
            self.assertGreater(plan_trimmed.trimmed_history_tokens_est, 0)

            # 3. Verbose summary must NOT crowd out recent full turns (max_summary_budget_share protection)
            verbose_comp = storage.create_compaction(
                session_id=s_long.id,
                summary_text="很长的摘要内容。" * 450,
                structured={},
                covered_message_ids=[m.id for m in long_history[:24]],
                start_message_id=long_history[0].id,
                end_message_id=long_history[23].id,
                model=MOCK_MODEL_ID,
                original_tokens_est=4000,
                summary_tokens_est=3000,
                saved_tokens_est=1000,
            )
            plan_protected = build_context(
                system_instruction="保持简洁",
                history_messages=long_history,
                user_text="回答最近一轮问题",
                memories=[],
                compactions=[verbose_comp],
                num_ctx=4096,
                reserve_output_tokens=1024,
            )
            final_blob = "\n".join(str(m.get("content", "")) for m in plan_protected.messages)
            self.assertIn("UNIQ_0033", final_blob, "最近一轮完整对话必须受到保护，不得被冗长摘要挤掉")
        finally:
            await client.aclose()

    async def test_final1_invalidated_and_derived_summaries_scrubbed_from_db_backup_and_exports(self):
        import io
        import zipfile
        from christmas_eve.backup import (
            create_personal_backup_zip,
            export_all_sessions_payload,
            export_session_payload,
        )

        client, storage, harness = self._make_harness(
            compaction_config=CompactionPolicyConfig(max_active_summaries_before_rollup=10)
        )
        try:
            sess = storage.create_session("隐私摘要清理测试", trust_zone="mock", model=MOCK_MODEL_ID)
            # Group 1 (msgs 0..9): contains secret to be deleted + secret to be edited
            m_group1 = self._seed_messages(storage, sess.id, 10)
            storage.update_message_content(
                m_group1[1]["id"],
                "机密内容 DELETE_SECRET_ALPHA_111，预算 66778 元，仅内部可见。" + ("敏感详情背景说明。" * 25),
            )
            storage.update_message_content(
                m_group1[3]["id"],
                "待编辑隐私 EDIT_OLD_SECRET_333，合同编号 CNT-9988。" + ("待修改详情说明。" * 25),
            )
            await harness.compact_session(sess.id, keep_tail=2)
            v1 = storage.list_compactions(sess.id, only_active=True)[0]
            self.assertIn("DELETE_SECRET_ALPHA_111", v1.summary_text)

            # Regenerate v1 -> v2 (v1 becomes superseded, v2 active) AND create a derived rollup v3 referencing v2
            regen = await harness.regenerate_compaction(sess.id, v1.id)
            v2_id = regen["compaction"]["id"]
            v3 = storage.create_compaction(
                session_id=sess.id,
                summary_text="衍生汇总摘要包含 DELETE_SECRET_ALPHA_111 与 EDIT_OLD_SECRET_333",
                structured={"confirmed_facts": ["衍生事实 DELETE_SECRET_ALPHA_111"]},
                covered_message_ids=v1.covered_message_ids,
                start_message_id=v1.start_message_id,
                end_message_id=v1.end_message_id,
                model=MOCK_MODEL_ID,
                trigger_mode="rollup",
                parent_compaction_ids=[v2_id],
                supersede_ids=[v2_id],
            )

            # Group 2 (msgs 10..21): completely unaffected range!
            m_group2 = self._seed_messages(storage, sess.id, 12)
            storage.update_message_content(
                m_group2[2]["id"],
                "未受影响的重要记录 UNAFFECTED_KEEP_BETA_222，日期 2026-09-01。" + ("正常业务说明。" * 25),
            )
            await harness.compact_session(sess.id, keep_tail=4)
            active_before = storage.list_compactions(sess.id, only_active=True)
            self.assertEqual(len(active_before), 2)
            summary_b = next(c for c in active_before if c.id != v3.id)
            self.assertIn("UNAFFECTED_KEEP_BETA_222", summary_b.summary_text)

            # 1. Delete message #1 -> ALL covering & derived summaries (v1 superseded, v2 superseded, v3 active) MUST be invalidated & scrubbed!
            storage.delete_message(m_group1[1]["id"])
            for cid in (v1.id, v2_id, v3.id):
                rec = storage.get_compaction(cid)
                self.assertEqual(rec.status, "invalidated")
                self.assertEqual(rec.summary_text, "")
                self.assertEqual(rec.structured, {})

            # Raw SQLite file bytes on disk MUST have ZERO trace of DELETE_SECRET_ALPHA_111!
            self.assertNotIn(b"DELETE_SECRET_ALPHA_111", self.db_path.read_bytes())

            # Unaffected Summary B and unaffected original messages MUST stay 100% intact!
            sb_after = storage.get_compaction(summary_b.id)
            self.assertEqual(sb_after.status, "active")
            self.assertIn("UNAFFECTED_KEEP_BETA_222", sb_after.summary_text)
            live_contents = [m.content for m in storage.list_messages(sess.id)]
            self.assertTrue(any("UNAFFECTED_KEEP_BETA_222" in c for c in live_contents))

            # 2. Edit message #3 -> old text EDIT_OLD_SECRET_333 scrubbed from DB as well!
            storage.update_message_content(m_group1[3]["id"], "修改后的公开安全文本 PUBLIC_SAFE_444。")
            self.assertNotIn(b"EDIT_OLD_SECRET_333", self.db_path.read_bytes())

            # 3. Personal backup ZIP & JSON session exports MUST contain ZERO scrubbed secrets & ONLY active compactions!
            _, zip_bytes, manifest = create_personal_backup_zip(storage)
            self.assertEqual(manifest["counts"]["session_compactions"], 1)
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                bak_db_bytes = zf.read("assistant.db")
            self.assertNotIn(b"DELETE_SECRET_ALPHA_111", bak_db_bytes)
            self.assertNotIn(b"EDIT_OLD_SECRET_333", bak_db_bytes)
            self.assertIn(b"UNAFFECTED_KEEP_BETA_222", bak_db_bytes)

            s_exp = export_session_payload(storage, sess.id)
            all_exp = export_all_sessions_payload(storage)
            self.assertEqual(len(s_exp["compactions"]), 1)
            self.assertEqual(s_exp["compactions"][0]["id"], summary_b.id)
            self.assertNotIn("DELETE_SECRET_ALPHA_111", json.dumps(s_exp, ensure_ascii=False))
            self.assertNotIn("EDIT_OLD_SECRET_333", json.dumps(all_exp, ensure_ascii=False))

            # 4. HTTP document export also excludes invalidated summaries!
            with patch.dict(
                os.environ,
                {"CE_DATA_DIR": str(self.data_dir), "CE_WORKSPACE_DIR": str(self.workspace_dir)},
            ):
                with TestClient(app) as tc:
                    token = tc.get("/").headers["X-CE-Token"]
                    r_md = tc.get(f"/api/sessions/{sess.id}/export?fmt=md", headers={"X-CE-Token": token})
                    self.assertEqual(r_md.status_code, 200)
                    md_text = r_md.content.decode("utf-8")
                    self.assertNotIn("DELETE_SECRET_ALPHA_111", md_text)
                    self.assertNotIn("EDIT_OLD_SECRET_333", md_text)
                    self.assertIn("UNAFFECTED_KEEP_BETA_222", md_text)
        finally:
            await client.aclose()

    async def test_final2_history_recall_multi_hit_prioritizes_tail_corrections(self):
        from christmas_eve.compaction import search_session_history_messages

        storage = Storage(self.db_path)
        sess = storage.create_session("多命中与末尾更正回查", trust_zone="mock", model=MOCK_MODEL_ID)

        # Single >8,000-char message with obsolete budget at HEAD and final correction at TAIL!
        filler = "常规项目筹备背景与物资清单核对流程补充说明，不含任何预算或场地修改决定。" * 12
        long_msg = (
            "【初稿】初步预算暂定 50000 元，活动场地初定兰花厅。\n\n"
            + ("\n\n".join([filler] * 22))
            + "\n\n【重要更正】废止前面的初稿方案，最终决定将预算修改为 83591 元，场地最终确定改为梅花厅，以此为准！"
        )
        self.assertGreater(len(long_msg), 8000)
        m_long = storage.add_message(sess.id, "user", long_msg, model=MOCK_MODEL_ID)

        res = search_session_history_messages(storage.list_messages(sess.id), query="预算 场地")
        self.assertEqual(res["match_count"], 1)
        m0 = res["matches"][0]
        self.assertEqual(m0["message_id"], m_long.id)
        self.assertTrue(m0["has_correction_cue"])
        self.assertIn("83591", m0["excerpt"], "末尾更正后的预算 83591 必须出现在回查片段中")
        self.assertIn("梅花厅", m0["excerpt"], "末尾更正后的场地梅花厅必须出现在回查片段中")

        # Across multiple turns: later turn with explicit correction MUST outrank earlier obsolete turn!
        sess2 = storage.create_session("跨轮次更正优先", trust_zone="mock", model=MOCK_MODEL_ID)
        m_old = storage.add_message(sess2.id, "user", "关于预算，我们先按 50000 元估算。")
        storage.add_message(sess2.id, "assistant", "好的，先记下 50000 元。")
        m_new = storage.add_message(sess2.id, "user", "更正一下：预算最终决定修改为 83591 元，以此为准！")
        res2 = search_session_history_messages(storage.list_messages(sess2.id), query="预算")
        self.assertGreaterEqual(res2["match_count"], 2)
        self.assertEqual(res2["matches"][0]["message_id"], m_new.id)
        self.assertTrue(res2["matches"][0]["has_correction_cue"])
        self.assertNotEqual(res2["matches"][0]["message_id"], m_old.id)

    async def test_final3_history_recall_searches_compacted_persisted_attachments_with_isolation_and_budget(self):
        from christmas_eve.compaction import search_session_history_messages

        client, storage, harness = self._make_harness()
        try:
            sess_a = storage.create_session("附件回查会话A", trust_zone="mock", model=MOCK_MODEL_ID)
            sess_b = storage.create_session("无关会话B", trust_zone="mock", model=MOCK_MODEL_ID)

            m_att = storage.add_message(
                sess_a.id,
                "user",
                "请帮我先看下这份供应商文件。" + ("常规沟通记录。" * 25),
                metadata={
                    "attachments": [
                        {
                            "id": "att_quote_1",
                            "name": "供应商报价单.pdf",
                            "ext": ".pdf",
                            "kind": "document",
                            "summary": "PDF · 2 页",
                            "context_text": (
                                "供应商常规条款。" * 20
                                + "\n最终确认条款：独家核验暗号 ATTACH_CODE_9021，最终报价修改为 46800 元，以此为准。"
                            ),
                        }
                    ]
                },
            )
            m_ack = storage.add_message(sess_a.id, "assistant", "已查看供应商文件并记下大意。" + ("确认记录。" * 25))
            # Seed 6 recent turns so m_att is covered by compaction
            self._seed_messages(storage, sess_a.id, 6)

            # Seed Session B with a cross-session secret attachment
            storage.add_message(
                sess_b.id,
                "user",
                "另一会话的附件",
                metadata={
                    "attachments": [
                        {
                            "id": "att_other_b",
                            "name": "机密B.pdf",
                            "kind": "document",
                            "context_text": "跨会话机密 CROSS_SESS_ATTACH_7777，报价 46800 元。",
                        }
                    ]
                },
            )

            # Create an active summary covering m_att + m_ack that intentionally omits ATTACH_CODE_9021
            comp = storage.create_compaction(
                session_id=sess_a.id,
                summary_text="### 当前任务目标\n核对供应商资料。",
                structured={"task_goal": "核对供应商资料"},
                covered_message_ids=[m_att.id, m_ack.id],
                start_message_id=m_att.id,
                end_message_id=m_ack.id,
                model=MOCK_MODEL_ID,
                original_tokens_est=1200,
                summary_tokens_est=120,
                saved_tokens_est=1080,
            )

            # 1. CPU history recall locates the compacted persisted attachment text cleanly within token_budget!
            hit = search_session_history_messages(
                storage.list_messages(sess_a.id),
                query="ATTACH_CODE_9021 报价",
                compacted_ids=set(comp.covered_message_ids),
                token_budget=500,
            )
            self.assertGreaterEqual(hit["match_count"], 1)
            self.assertLessEqual(hit["estimated_tokens"], 500)
            att_hit = next((m for m in hit["matches"] if m.get("match_source") == "attachment"), None)
            self.assertIsNotNone(att_hit)
            self.assertEqual(att_hit["attachment_name"], "供应商报价单.pdf")
            self.assertEqual(att_hit["message_id"], m_att.id)
            self.assertTrue(att_hit["is_compacted"])
            self.assertIn("46800", att_hit["excerpt"])
            self.assertIn("ATTACH_CODE_9021", att_hit["excerpt"])

            # 2. Strict session isolation: Session B's attachment NEVER appears!
            iso = search_session_history_messages(
                storage.list_messages(sess_a.id),
                query="CROSS_SESS_ATTACH_7777",
            )
            self.assertEqual(iso["match_count"], 0)

            # 3. Non-tool fallback recall in build_context also injects the attachment excerpt!
            plan = build_context(
                system_instruction="简洁",
                history_messages=storage.list_messages(sess_a.id),
                user_text="我之前上传的供应商报价单里最终报价和暗号是多少？",
                memories=[],
                compactions=[comp],
                num_ctx=8192,
                allow_fallback_history_recall=True,
            )
            self.assertTrue(plan.history_recall_used)
            ctx_blob = "\n".join(str(m.get("content", "")) for m in plan.messages)
            self.assertIn("供应商报价单.pdf", ctx_blob)
            self.assertIn("46800", ctx_blob)

            # 4. Deleting the message removes its persisted attachment from recall immediately!
            storage.delete_message(m_att.id)
            after_del = search_session_history_messages(storage.list_messages(sess_a.id), query="ATTACH_CODE_9021")
            self.assertEqual(after_del["match_count"], 0)
        finally:
            await client.aclose()

    async def test_final5_regenerate_compaction_enforces_net_savings_and_preserves_valid_prior_summary(self):
        # Mock Ollama returning a deliberately bloated summary larger than the covered messages!
        def bloated_summary_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/api/tags":
                return httpx.Response(
                    200,
                    json={"models": [{"name": "qwen-bloat:latest", "capabilities": ["completion"]}]},
                )
            if req.url.path == "/api/chat":
                huge_items = [f"极度冗长重复细节说明条目编号 {i}：" + ("铺陈细节描述内容。" * 14) for i in range(12)]
                payload = {
                    "task_goal": "冗长测试目标",
                    "confirmed_facts": huge_items[:6],
                    "user_requirements": huge_items[6:],
                }
                return httpx.Response(
                    200,
                    json={
                        "message": {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)},
                        "done": True,
                        "prompt_eval_count": 200,
                        "eval_count": 500,
                    },
                )
            return httpx.Response(404)

        client, storage, harness = self._make_harness(transport=httpx.MockTransport(bloated_summary_handler))
        try:
            sess = storage.create_session("重建摘要净收益保护", trust_zone="local", model="qwen-bloat:latest")
            msgs = self._seed_messages(storage, sess.id, 8)
            covered = msgs[:4]
            # Seed a genuinely compact, valid existing v1 summary
            valid_v1 = storage.create_compaction(
                session_id=sess.id,
                summary_text="### 当前任务目标\n原精炼有效摘要 v1。",
                structured={"task_goal": "原精炼有效摘要 v1"},
                covered_message_ids=[m["id"] for m in covered],
                start_message_id=covered[0]["id"],
                end_message_id=covered[-1]["id"],
                model="qwen-bloat:latest",
                original_tokens_est=700,
                summary_tokens_est=180,
                saved_tokens_est=520,
            )

            res = await harness.regenerate_compaction(sess.id, valid_v1.id, model="qwen-bloat:latest")
            self.assertTrue(res["skipped_no_savings"], "无净收益的新摘要不得替换原有效摘要")
            self.assertFalse(res["regenerated"])
            self.assertEqual(res["compaction"]["id"], valid_v1.id)
            self.assertEqual(res["compaction"]["version"], 1)

            # Confirm SQLite STILL holds ONLY valid_v1 active and completely unchanged!
            active = storage.list_compactions(sess.id, only_active=True)
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0].id, valid_v1.id)
            self.assertEqual(active[0].summary_text, "### 当前任务目标\n原精炼有效摘要 v1。")
        finally:
            await client.aclose()

    async def test_first_turn_edit_delete_and_rewind_scrub_derived_titles_and_audits(self):
        client, storage, harness = self._make_harness()
        try:
            async def send(text, sid=None):
                req = HarnessRequest(model=MOCK_MODEL_ID, message=text, use_memory=False, session_id=sid)
                events = [event async for event in harness.run_stream(req)]
                self.assertFalse([e for e in events if e["type"] == "error"])
                return next(e for e in events if e["type"] == "run_started")

            marker = "PRIVATE_FIRST_736"
            start = await send(marker)
            sid = start["session_id"]
            first = storage.list_messages(sid)[0]
            self.assertEqual(start["session_title"], marker)
            self.assertEqual(storage.get_session(sid).title, marker)
            await send("下一条仍需保留", sid)
            other = await send("另一个对话")
            original = storage.get_audit_run(start["run_id"])
            self.assertIn(marker, str(original.prompt_snapshot))
            old_revision = storage.get_session(sid).history_revision

            storage.update_message_content(first.id, "修改后的文字")
            self.assertEqual(storage.get_session(sid).title, "修改后的文字")
            runs = storage.list_audit_runs(session_id=sid)
            self.assertEqual(len(runs), 2)
            self.assertTrue(all(not r.prompt_snapshot and not r.tool_events and not r.error_message for r in runs))
            self.assertEqual(storage.get_audit_run(original.id).output_tokens, original.output_tokens)
            self.assertTrue(storage.get_audit_run(other["run_id"]).prompt_snapshot)
            storage.add_audit_run(original.model_copy(update={"id": "late"}), expected_revision=old_revision)
            self.assertIsNone(storage.get_audit_run("late"))

            storage.delete_message(first.id)
            self.assertEqual(storage.get_session(sid).title, "下一条仍需保留")
            third = await send("回退前的临时内容", sid)
            self.assertTrue(storage.get_audit_run(third["run_id"]).prompt_snapshot)
            first_remaining = storage.list_messages(sid)[0]
            storage.rewind_session_from_message(sid, first_remaining.id, inclusive=True)
            self.assertEqual(storage.get_session(sid).title, "新对话")
            self.assertFalse(storage.get_audit_run(third["run_id"]).prompt_snapshot)
            self.assertEqual((await send("重新开始", sid))["session_title"], "重新开始")
        finally:
            await client.aclose()

    async def test_explicit_history_request_prefetches_for_tool_capable_model_only_when_enabled(self):
        client, storage, harness = self._make_harness()
        try:
            sess = storage.create_session(trust_zone="mock", model=MOCK_MODEL_ID)
            secret = "TRAVEL_8351"
            msg = storage.add_message(sess.id, "user", "帮我看看。", metadata={"attachments": [{
                "name": "交通须知.txt", "kind": "document",
                "context_text": "行程说明。" * 800 + f"凭证编号 {secret}，签到点北门。",
            }]})
            ack = storage.add_message(sess.id, "assistant", "已看完。")
            storage.create_compaction(
                session_id=sess.id, summary_text="已看过说明。", structured={},
                covered_message_ids=[msg.id, ack.id], start_message_id=msg.id, end_message_id=ack.id,
                model=MOCK_MODEL_ID, original_tokens_est=4000, summary_tokens_est=100, saved_tokens_est=3900,
            )
            question = "刚才发的交通须知附件中的凭证编号和签到点是什么？"
            # Tiny windows must keep the matching text at the very end of the file.
            from christmas_eve.context import estimate_tokens
            for window in (2048, 3072, 4096, 8192):
                plan = build_context(
                    system_instruction="简洁", history_messages=storage.list_messages(sess.id),
                    user_text=question, memories=[], compactions=storage.list_compactions(sess.id),
                    allow_fallback_history_recall=True, num_ctx=window,
                )
                block = plan.messages[-1]["content"].split("</recalled_original_history>")[0]
                self.assertIn(secret, block)
                self.assertIn("北门", block)
                self.assertLessEqual(estimate_tokens(block + "</recalled_original_history>"),
                                     min(550, max(260, int((window - min(1024, window // 3)) * 0.12))))
            tool = "search_conversation_history"
            for text, tools, cap, expected in (
                ("帮我写一份预算方案", [tool], 3, False),
                (question, [], 3, False),
                (question, [tool], 0, False),
                (question, [tool], 3, True),
            ):
                req = HarnessRequest(model=MOCK_MODEL_ID, message=text, session_id=sess.id, use_memory=False,
                                     enabled_tools=tools, max_tool_calls=cap, num_ctx=16384)
                events = [e async for e in harness.run_stream(req)]
                plan = next(e for e in events if e["type"] == "context_ready")
                self.assertEqual(plan["history_recall_used"], expected)
                run = storage.list_audit_runs(session_id=sess.id)[0]
                last_prompt = run.prompt_snapshot[-1]["content"]
                self.assertEqual(secret in last_prompt, expected)
                if expected:
                    self.assertIn("交通须知.txt", last_prompt)
                    self.assertIn("北门", last_prompt)
                    self.assertIn("</recalled_original_history>", last_prompt)
                    self.assertNotIn(secret, storage.list_messages(sess.id)[-2].content)
        finally:
            await client.aclose()


if __name__ == "__main__":
    unittest.main()
