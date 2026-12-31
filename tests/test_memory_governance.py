from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import time
import unittest
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from apps.assistant.api import app
from christmas_eve.context import build_context, estimate_tokens, select_memories
from christmas_eve.harness import AgentHarness, HarnessRequest
from christmas_eve.memory import (
    analyze_memory_organization,
    evaluate_extraction_skip,
    select_extraction_candidates,
)
from christmas_eve.memory_config import DEFAULT_MEMORY_CONFIG, MemoryPolicyConfig
from christmas_eve.ollama import MOCK_MODEL_ID, MockModel, Ollama
from christmas_eve.storage import MemoryCapacityError, Storage
from christmas_eve.tools import create_default_registry


class MemoryGovernanceUnitTest(unittest.TestCase):
    def test_distinct_dates_pause_and_personal_recall(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Storage(Path(tmp) / "assistant.db")
            for day in "三五":
                db.create_memory(f"每周{day}下午两点在图书馆参加心理学读书会")
            paused = db.create_memory("暂停的个人资料")
            db.update_memory(paused.id, enabled=False)
            name = db.create_memory("我的名字叫小林", category="profile")
            food = db.create_memory("我对花生过敏", category="fact")
            records = db.list_memories()
            org = analyze_memory_organization(records)
            self.assertFalse(org["duplicates"])
            self.assertFalse(org["unused_auto"])
            for query, target in (("我叫什么？", name), ("你知道我叫什么名字吗？", name),
                                  ("我对什么过敏？", food), ("能推荐点适合我吃的零食吗？", food)):
                chosen = select_memories(records, query)[0]
                self.assertEqual([m["id"] for m in chosen], [target.id])
            self.assertFalse(select_memories(records, "现在几点了？")[0])
            selected, _ = select_extraction_candidates("我想更新暂停的个人资料", records)
            self.assertNotIn(paused.id, [m.id for m in selected])

    def test_last_slot_is_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Storage(Path(tmp) / "assistant.db")
            db.set_memory_capacity(10)
            for i in range(9):
                db.create_memory(str(i))
            gate = Barrier(2)

            def write(origin):
                gate.wait(timeout=4)
                try:
                    db.create_memory("第十条", origin=origin)
                    return True
                except MemoryCapacityError:
                    return False

            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(sum(pool.map(write, ["auto", "manual"])), 1)
            self.assertEqual(len(db.list_memories()), 10)

    def test_centralized_defaults_and_token_budgets(self):
        cfg = DEFAULT_MEMORY_CONFIG
        self.assertEqual(cfg.max_memories_capacity, 200)
        self.assertEqual(cfg.max_memory_chars, 150)
        self.assertEqual(cfg.max_recall_count, 6)
        self.assertAlmostEqual(cfg.recall_token_budget_ratio, 0.05)
        self.assertEqual(cfg.recall_token_absolute_max, 1000)
        self.assertAlmostEqual(cfg.capacity_warning_ratio, 0.80)

        # 5% of 8192 = 409; 5% of 32768 = 1638 -> clamped to 1000!
        self.assertEqual(cfg.recall_token_budget(8192), 409)
        self.assertEqual(cfg.recall_token_budget(32768), 1000)

        # Capacity states: <80% normal, >=80% warning, >=100% full
        self.assertEqual(cfg.evaluate_capacity(159)["state"], "normal")
        self.assertEqual(cfg.evaluate_capacity(160)["state"], "warning")
        self.assertTrue(cfg.evaluate_capacity(160)["can_add"])
        self.assertEqual(cfg.evaluate_capacity(200)["state"], "full")
        self.assertFalse(cfg.evaluate_capacity(200)["can_add"])

    def test_selective_recall_zero_for_unrelated_and_respects_count_and_token_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            storage = Storage(Path(tmp) / "assistant.db")
            # Seed diverse personal profiles, facts, projects, and domain preferences (no universal response-style pref).
            unrelated_items = [
                ("我是研二计算机学生，平时用 Windows 电脑。", "profile", "global"),
                ("我业余喜欢养多肉植物和月季。", "profile", "global"),
                ("我住在杭州西湖区，周末喜欢骑行。", "fact", "global"),
                ("我不吃香菜和内脏，咖啡只喝冰美式。", "fact", "global"),
                ("我家里养了一只叫团子的三花猫。", "fact", "global"),
                ("我正在推进 Ecphory Harness 本地 AI 项目。", "project", "global"),
                ("我下半年准备考驾照科目三。", "project", "global"),
                ("旅游攻略喜欢避开热门网红点。", "preference", "global"),
                ("买电子产品前习惯对比性价比和功耗。", "preference", "global"),
                ("整理会议记录先列待办人和截止日期。", "preference", "会议"),
            ]
            for text, cat, scope in unrelated_items:
                storage.create_memory(text, category=cat, scope=scope)

            all_mems = storage.list_memories(only_enabled=True)

            # 1. Pure knowledge question recalls ZERO unrelated personal memories!
            plan_zero = build_context(
                system_instruction="",
                history_messages=[],
                user_text="标准大气压下水的沸点是多少摄氏度？",
                memories=all_mems,
                num_ctx=8192,
            )
            self.assertEqual(plan_zero.cited_memories, [])
            self.assertEqual(plan_zero.memory_tokens_estimated, 0)
            self.assertEqual(plan_zero.excluded_memory_count, len(all_mems))
            self.assertGreaterEqual(plan_zero.memory_retrieval_ms, 0.0)
            self.assertNotIn("<user_memory_context", plan_zero.messages[-1]["content"])

            # 2. Turning off use_memory injects zero memories even on directly relevant queries.
            plan_off = build_context(
                system_instruction="",
                history_messages=[],
                user_text="帮我规划 Ecphory Harness 项目下一步",
                memories=all_mems,
                use_memory=False,
            )
            self.assertEqual(plan_off.cited_memories, [])
            self.assertEqual(plan_off.memory_tokens_estimated, 0)

            # 3. Hard count limit (<=6) AND hard token budget (including wrapper & category headers!).
            for i in range(12):
                storage.create_memory(
                    f"关于 Ecphory Harness 项目第 {i + 1} 条重要架构设计记录，包含本地上下文与显存约束。",
                    category="project",
                    scope="项目",
                )
            big_mems = storage.list_memories(only_enabled=True)
            selected, _, block, mem_tokens, budget, _ = select_memories(
                big_mems,
                "帮我梳理 Ecphory Harness 项目架构",
                num_ctx=4096,  # 5% of 4096 = 204 tokens
            )
            self.assertLessEqual(len(selected), 6)
            self.assertEqual(budget, 204)
            self.assertLessEqual(mem_tokens, budget)
            self.assertEqual(mem_tokens, estimate_tokens(block))
            self.assertIn("【项目目标】", block)

    def test_legacy_db_compatibility_no_truncation_and_capacity_lowering_keeps_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            long_legacy_text = "这是一条非常长的历史记忆，用来验证升级兼容时绝对不会被截断或自动删除。" * 6
            self.assertGreater(len(long_legacy_text), 150)

            conn = sqlite3.connect(db_path)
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
                """
            )
            conn.execute(
                "INSERT INTO memories VALUES ('mem_oldlong', ?, 'profile', 'global', 1, NULL, NULL, '旧数据', 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
                (long_legacy_text,),
            )
            conn.commit()
            conn.close()

            storage = Storage(db_path)
            rec = storage.get_memory("mem_oldlong")
            self.assertIsNotNone(rec)
            self.assertEqual(rec.content, long_legacy_text)
            self.assertTrue(rec.protected)  # Existing manual memories gain protection on migration.

            # Add 14 more memories (total 15), then lower capacity limit to 10 -> ZERO memories deleted!
            for i in range(14):
                storage.create_memory(f"记忆条目 {i}", category="fact", origin="auto", protected=False)
            storage.set_memory_capacity(10)
            stats = storage.get_memory_stats()
            self.assertEqual(stats["used"], 15)
            self.assertEqual(stats["limit"], 10)
            self.assertTrue(stats["over_limit"])
            self.assertEqual(stats["state"], "full")
            self.assertFalse(stats["can_add"])
            self.assertEqual(len(storage.list_memories()), 15)

            # Chats & notebooks do NOT count toward memory capacity!
            sess = storage.create_session("聊天记录")
            storage.add_message(sess.id, "user", "hello")
            nb = storage.create_notebook("专题本")
            storage.add_notebook_source(nb.id, title="文档", content="正文")
            self.assertEqual(storage.get_memory_stats()["used"], 15)

            # Organization analysis flags over-length & excludes protected manual memories from unused_auto.
            org = analyze_memory_organization(storage.list_memories())
            self.assertTrue(any(m["id"] == "mem_oldlong" for m in org["over_length"]))
            self.assertFalse(any(m["id"] == "mem_oldlong" for m in org["unused_auto"]))

    def test_extraction_skip_and_selective_candidate_budget(self):
        skip_k, reason_k = evaluate_extraction_skip("标准大气压下水的沸点是多少摄氏度？")
        self.assertTrue(skip_k)
        self.assertTrue(len(reason_k) > 0)

        skip_pref, _ = evaluate_extraction_skip("以后回答请尽量简洁，先给结论")
        self.assertFalse(skip_pref)

        with tempfile.TemporaryDirectory() as tmp:
            storage = Storage(Path(tmp) / "assistant.db")
            conflict_mem = storage.create_memory("以后回答请尽量详细展开", category="preference", scope="global")
            for i in range(30):
                storage.create_memory(f"不相关的杂项记录编号 {i}，关于天气和日常琐事。", category="fact", scope="杂项")
            selected, est_tokens = select_extraction_candidates(
                "以后回答请尽量简洁，不要太详细",
                storage.list_memories(),
                num_ctx=8192,
            )
            self.assertLessEqual(len(selected), DEFAULT_MEMORY_CONFIG.extraction_max_candidates)
            self.assertLessEqual(est_tokens, DEFAULT_MEMORY_CONFIG.extraction_token_budget(8192))
            self.assertEqual(selected[0].id, conflict_mem.id)


class MemoryGovernanceAsyncAndApiTest(unittest.IsolatedAsyncioTestCase):
    async def test_short_phrases_negation_and_status_redaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = Storage(root / "assistant.db")
            async with httpx.AsyncClient() as client:
                h = AgentHarness(storage=db, ollama=Ollama(client), mock_model=MockModel(),
                                 tools=create_default_registry(root / "workspace"))
                async def extract(msg):
                    return await h.extract_memories_for_turn(
                        user_message=msg, assistant_reply="", model=MOCK_MODEL_ID, message_id=msg,
                        debounce_ms=0, mode="auto")
                for msg in ("我叫小林", "我姓王", "我住上海", "我爱吃草莓。"):
                    result = await extract(msg)
                    self.assertEqual(len(result["applied"]), 1, msg)
                for msg in ("请不要忘记我爱吃草莓", "别忘掉我叫小林", "项目管理是什么？",
                            "帮我详细解释一下彩虹为什么会出现？", "我叫什么？"):
                    result = await extract(msg)
                    self.assertTrue(result["skipped"], msg)
                self.assertEqual(len(db.list_memories()), 4)
                record = h.get_extraction_status("我叫小林")["applied"][0]["memory"]
                db.update_memory(record["id"], enabled=False)
                self.assertNotIn("小林", json.dumps(h.get_extraction_status("我叫小林"), ensure_ascii=False))
                db.delete_memory(record["id"])
                self.assertFalse(h.get_extraction_status("我叫小林")["applied"])

    async def test_full_prompt_budget_ollama_errors_and_forget_id_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = Storage(root / "assistant.db")
            target = db.create_memory("我对花生过敏", category="fact")
            paused = db.create_memory("测试停用内容")
            db.update_memory(paused.id, enabled=False)

            class Stub(Ollama):
                response = '{"actions":[]}'
                async def model_infos(self):
                    from christmas_eve.runtime import ModelInfo
                    return [ModelInfo(id="test", label="test", provider="ollama", trust_zone="local",
                                      execution_location="本地测试", capabilities=["completion"])]

                async def stream(self, model, messages, **kwargs):
                    self.sent = messages
                    if self.response is None:
                        raise ValueError("离线")
                    yield {"text": self.response}
                    yield {"done": True}

            async with httpx.AsyncClient() as client:
                stub = Stub(client)
                h = AgentHarness(storage=db, ollama=stub, mock_model=MockModel(),
                                 tools=create_default_registry(root / "workspace"))

                async def extract(text, ctx=8192):
                    return await h.extract_memories_for_turn(user_message=text, assistant_reply="助手回复" * 300,
                                                             model="test", num_ctx=ctx, debounce_ms=0)
                for ctx in (2048, 4096, 8192, 32768):
                    result = await extract("以后先给结论。" + "普通会议文字" * 400, ctx)
                    self.assertEqual(result["status"], "completed")
                    sent_cost = sum(estimate_tokens(m["content"]) + 6 for m in stub.sent)
                    self.assertLessEqual(sent_cost, result["prompt_tokens_estimated"])
                    self.assertLessEqual(result["prompt_tokens_estimated"], DEFAULT_MEMORY_CONFIG.extraction_token_budget(ctx))
                    self.assertNotIn(paused.content, str(stub.sent))
                for invalid in (None, "解析失败", '{"actions":[{"op":"add"}]}'):
                    stub.response = invalid
                    self.assertEqual((await extract("我是园艺新手"))["status"], "error")
                stub.response = json.dumps({"actions": [{"op": "forget", "target_id": target.id}]})
                result = await extract("请忘掉我的花生过敏记录")
                self.assertIsNotNone(db.get_memory(target.id))
                self.assertEqual(result["candidates"][0]["content"], target.content)
                h.accept_memory_candidate(result["candidates"][0]["id"])
                self.assertIsNone(db.get_memory(target.id))

    async def test_capacity_full_blocks_add_but_allows_conflict_update_and_never_auto_deletes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            storage = Storage(root / "assistant.db")
            storage.set_memory_capacity(10)
            # Fill to 10/10 (including one preference we will conflict-update).
            pref = storage.create_memory("以后回答请尽量详细展开", category="preference", scope="global")
            for i in range(9):
                storage.create_memory(f"已有事实 {i}", category="fact", scope="杂项", origin="auto", protected=False)

            def fail_handler(req):
                raise httpx.ConnectError("offline", request=req)

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(fail_handler),
                base_url="http://127.0.0.1:11434",
            ) as client:
                harness = AgentHarness(
                    storage=storage,
                    ollama=Ollama(client),
                    mock_model=MockModel(chunk_delay_s=0.001),
                    tools=create_default_registry(root / "workspace"),
                    memory_config=MemoryPolicyConfig(extraction_debounce_ms=0),
                )

                # 1. Trying to ADD a brand new memory at 10/10 is blocked; count stays 10, nothing deleted.
                add_res = await harness.extract_memories_for_turn(
                    user_message="请记住：我非常喜欢古典吉他音乐",
                    assistant_reply="好的",
                    model=MOCK_MODEL_ID,
                    mode="auto",
                    debounce_ms=0,
                )
                self.assertTrue(add_res["capacity_blocked"])
                self.assertEqual(add_res["applied"], [])
                self.assertEqual(len(storage.list_memories()), 10)

                # 2. Conflicting preference at 10/10 STILL UPDATES existing memory in place!
                upd_res = await harness.extract_memories_for_turn(
                    user_message="以后回答请尽量简洁一点",
                    assistant_reply="好的",
                    model=MOCK_MODEL_ID,
                    mode="auto",
                    debounce_ms=0,
                )
                self.assertEqual(upd_res["applied"], [])
                self.assertEqual(storage.get_memory(pref.id).content, pref.content)
                candidate = upd_res["candidates"][0]
                self.assertEqual(candidate["op"], "update")
                accepted = harness.accept_memory_candidate(candidate["id"])
                self.assertEqual(accepted["memory"]["id"], pref.id)
                self.assertNotEqual(storage.get_memory(pref.id).content, pref.content)
                self.assertEqual(len(storage.list_memories()), 10)
                self.assertTrue(storage.get_memory(pref.id).protected)

    async def test_rapid_followup_preempts_background_extraction_and_resumes_when_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            storage = Storage(root / "assistant.db")

            call_log: list[str] = []
            started = asyncio.Event()

            class SlowExtractOllama(Ollama):
                async def model_infos(self):
                    from christmas_eve.runtime import ModelInfo

                    return [
                        ModelInfo(
                            id="local-test:7b",
                            label="local-test:7b",
                            provider="ollama",
                            trust_zone="local",
                            execution_location="本机测试",
                            capabilities=["completion"],
                        )
                    ]

                async def stream(self, model, messages, *, cancel_event=None, **kwargs):
                    is_extract = "长期记忆整理器" in str(messages[0].get("content", ""))
                    if is_extract:
                        call_log.append("extract_start")
                        started.set()
                        # Simulate being blocked before the first response headers arrive.
                        try:
                            await asyncio.sleep(0.8)
                        except asyncio.CancelledError:
                            if cancel_event and cancel_event.is_set():
                                call_log.append("extract_preempted")
                            raise
                        call_log.append("extract_finished")
                        yield {
                            "text": json.dumps(
                                {
                                    "actions": [
                                        {
                                            "op": "add",
                                            "target_id": None,
                                            "category": "preference",
                                            "scope": "global",
                                            "content": "写技术文档偏好附带代码示例",
                                            "reason": "明确偏好",
                                            "confidence": 0.92,
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            )
                        }
                        yield {"done": True, "input_tokens": 120, "output_tokens": 40}
                    else:
                        call_log.append("main_chat")
                        await asyncio.sleep(0.02)
                        yield {"text": "主对话秒回结果"}
                        yield {"done": True, "input_tokens": 80, "output_tokens": 12}

            async with httpx.AsyncClient(base_url="http://127.0.0.1:11434") as client:
                cfg = MemoryPolicyConfig(extraction_debounce_ms=0, extraction_retry_idle_ms=120)
                harness = AgentHarness(
                    storage=storage,
                    ollama=SlowExtractOllama(client),
                    mock_model=MockModel(chunk_delay_s=0.001),
                    tools=create_default_registry(root / "workspace"),
                    memory_config=cfg,
                )

                # Start background extraction first (it acquires GPU lock and starts slow stream).
                ext_task = asyncio.create_task(
                    harness.extract_memories_for_turn(
                        user_message="我以后写技术文档喜欢多举代码示例",
                        assistant_reply="好的",
                        model="local-test:7b",
                        mode="auto",
                        message_id="msg_t1",
                        debounce_ms=0,
                    )
                )
                await asyncio.wait_for(started.wait(), 2)

                # Rapid follow-up main chat arrives -> MUST preempt extraction quickly without waiting 800ms!
                t0 = time.perf_counter()
                evs = [
                    ev
                    async for ev in harness.run_stream(
                        HarnessRequest(model="local-test:7b", message="1+1等于几？", enabled_tools=[])
                    )
                ]
                main_ms = (time.perf_counter() - t0) * 1000
                ext_res = await ext_task

                self.assertEqual(ext_res["status"], "preempted_deferred")
                self.assertEqual(call_log[:3], ["extract_start", "extract_preempted", "main_chat"])
                self.assertLess(main_ms, 350)  # Did NOT wait for the 800ms slow extraction!
                self.assertTrue(any(e.get("type") == "done" and e.get("status") == "completed" for e in evs))

                # Wait briefly for idle resume to complete the deferred extraction automatically without duplicates!
                for _ in range(40):
                    st = harness.get_extraction_status("msg_t1")
                    if st and st.get("status") == "completed":
                        break
                    await asyncio.sleep(0.06)

                final_st = harness.get_extraction_status("msg_t1")
                self.assertIsNotNone(final_st)
                self.assertEqual(final_st["status"], "completed")
                mems = storage.list_memories()
                self.assertEqual(len(mems), 1)
                self.assertIn("代码示例", mems[0].content)

    def test_http_api_capacity_settings_organize_and_merge_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_env = {k: os.environ.get(k) for k in ("CE_DATA_DIR", "CE_WORKSPACE_DIR", "CE_SAFE_MODE", "CE_MOCK_DELAY_S")}
            os.environ["CE_DATA_DIR"] = tmp
            os.environ["CE_WORKSPACE_DIR"] = str(Path(tmp) / "workspace")
            os.environ["CE_SAFE_MODE"] = "0"
            os.environ["CE_MOCK_DELAY_S"] = "0"
            try:
                with TestClient(app, base_url="http://127.0.0.1:8765") as client:
                    token = client.get("/").headers["X-CE-Token"]
                    headers = {"X-CE-Token": token}

                    # 1. Bootstrap & stats report defaults (200 limit, 150 max chars).
                    stats = client.get("/api/memories/stats", headers=headers).raise_for_status().json()
                    self.assertEqual(stats["limit"], 200)
                    self.assertEqual(stats["max_memory_chars"], 150)

                    # 2. Enforce 150-char ceiling on new manual memory.
                    r_long = client.post(
                        "/api/memories",
                        headers=headers,
                        json={"content": "超" * 151, "category": "fact"},
                    )
                    self.assertEqual(r_long.status_code, 400)

                    # 3. Create two near-duplicate memories and merge via /api/memories/organize & /merge.
                    m1 = client.post(
                        "/api/memories",
                        headers=headers,
                        json={"content": "我平时习惯用简洁的大白话沟通", "category": "preference"},
                    ).raise_for_status().json()
                    self.assertTrue(m1["protected"])

                    m2 = client.post(
                        "/api/memories",
                        headers=headers,
                        json={"content": "我平时习惯用简洁大白话方式沟通", "category": "preference"},
                    ).raise_for_status().json()

                    org = client.get("/api/memories/organize", headers=headers).raise_for_status().json()
                    self.assertGreaterEqual(len(org["duplicates"]), 1)

                    preview = {"keep_id": m1["id"], "remove_ids": [m2["id"]], "merged_content": "保留两条信息"}
                    rejected = client.post("/api/memories/merge", headers=headers, json=preview)
                    self.assertEqual(rejected.status_code, 400)
                    rejected = client.post("/api/memories/merge", headers=headers,
                                           json={**preview, "confirmed": True, "versions": {m1["id"]: "old"}})
                    self.assertEqual(rejected.status_code, 400)
                    self.assertEqual(client.get("/api/memories/stats", headers=headers).json()["used"], 2)
                    merged = client.post(
                        "/api/memories/merge",
                        headers=headers,
                        json={
                            "keep_id": m1["id"],
                            "remove_ids": [m2["id"]],
                            "merged_content": "沟通时偏好简洁的大白话",
                            "confirmed": True,
                            "versions": {m["id"]: m["updated_at"] for m in (m1, m2)},
                        },
                    ).raise_for_status().json()
                    self.assertEqual(merged["removed_count"], 1)
                    self.assertEqual(merged["stats"]["used"], 1)
                    self.assertTrue(merged["memory"]["protected"])

                    # 4. Adjust capacity to 10 via PATCH /api/memories/settings.
                    upd_stats = client.patch(
                        "/api/memories/settings",
                        headers=headers,
                        json={"capacity": 10},
                    ).raise_for_status().json()
                    self.assertEqual(upd_stats["limit"], 10)
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
