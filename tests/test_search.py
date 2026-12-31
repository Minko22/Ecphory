import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from apps.assistant.api import app
from christmas_eve.harness import AgentHarness
from christmas_eve.ollama import MOCK_MODEL_ID, MockModel, Ollama
from christmas_eve.search import search_all
from christmas_eve.storage import Storage
from christmas_eve.tools import create_default_registry


class FullTextSearchTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.db_path = self.data_dir / "assistant.db"
        self.workspace_dir = self.data_dir / "workspace"
        self.drafts_dir = self.data_dir / "drafts"
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self._tmp.cleanup()

    async def test_chinese_single_two_three_char_english_mixed_compacted_and_deleted(self):
        storage = Storage(self.db_path)

        # Create >60 sessions so we verify search does NOT stop at the recent 50 sidebar sessions!
        old_sess = storage.create_session("2025年终财务预算复盘", trust_zone="mock", model=MOCK_MODEL_ID)
        old_msgs = []
        for idx in range(10):
            old_msgs.append(
                storage.add_message(
                    old_sess.id,
                    "user" if idx % 2 == 0 else "assistant",
                    f"第{idx}轮：社区读书会预算审批与 Qwen4 显存优化讨论，编号 REC_{idx:03d}" + ("补充内容。" * 20),
                    metadata=(
                        {"attachments": [{"id": "att_1", "name": "季度预算表.xlsx", "context_text": "华东区销售额 98,500 元，包含 AlphaReport 明细"}]}
                        if idx == 0
                        else {}
                    ),
                )
            )

        # Compact old_sess so earlier messages are compacted originals!
        def fail_handler(req):
            raise httpx.ConnectError("Offline", request=req)

        async with httpx.AsyncClient(transport=httpx.MockTransport(fail_handler), base_url="http://127.0.0.1:11434") as cli:
            harness = AgentHarness(
                storage=storage,
                ollama=Ollama(cli),
                mock_model=MockModel(chunk_delay_s=0.001),
                tools=create_default_registry(self.workspace_dir, self.drafts_dir),
                default_workspace=self.workspace_dir,
            )
            await harness.compact_session(old_sess.id, keep_tail=4)

        # Push old_sess past top 50 sidebar sessions
        for i in range(55):
            storage.create_session(f"普通日常对话 {i}", trust_zone="mock", model=MOCK_MODEL_ID)

        # Add memory + notebook + source + note
        mem = storage.create_memory("每月家庭预算控制在 8000 元以内，喜欢周末参加读书会", category="preference", scope="理财")
        nb = storage.create_notebook("年度阅读与预算计划", description="记录书籍清单与年度预算")
        src = storage.add_notebook_source(nb.id, title="读书会书单.md", content="第一本：人类简史；讨论预算管理方法论。")
        note = storage.create_notebook_note(nb.id, title="书单总结", content="读书会推荐清单与 Qwen4 笔记")

        # 1. Single Chinese character ("预")
        r_1 = search_all(storage, "预")
        self.assertGreaterEqual(r_1["total"], 4)

        # 2. Two Chinese characters ("预算") -> hits session title, compacted original message, attachment, memory, notebook, source!
        r_2 = search_all(storage, "预算")
        types_hit = {item["type"] for item in r_2["results"]}
        self.assertTrue({"session", "message", "attachment", "memory", "notebook", "notebook_source"}.issubset(types_hit))
        # Verify compacted original message is found & flagged is_compacted=True!
        comp_hits = [item for item in r_2["results"] if item["type"] == "message" and item.get("is_compacted")]
        self.assertTrue(len(comp_hits) > 0, "必须能搜索到已被压缩的原始对话消息")
        self.assertTrue(all(item["highlights"] for item in r_2["results"]))

        # 3. Three Chinese characters ("读书会")
        r_3 = search_all(storage, "读书会")
        self.assertGreaterEqual(r_3["total"], 3)

        # 4. English case-insensitive ("alphareport") -> hits persisted attachment text!
        r_en = search_all(storage, "alphareport")
        self.assertTrue(any(item["type"] == "attachment" and item["attachment_name"] == "季度预算表.xlsx" for item in r_en["results"]))

        # 5. Mixed Chinese + English multi-term ("Qwen4 显存")
        r_mix = search_all(storage, "qwen4 显存")
        self.assertTrue(any(item["type"] == "message" and item["session_id"] == old_sess.id for item in r_mix["results"]))

        # 6. Scope filtering
        r_mem_only = search_all(storage, "读书会", scope="memories")
        self.assertTrue(all(item["type"] == "memory" for item in r_mem_only["results"]))
        self.assertEqual(len(r_mem_only["results"]), 1)

        # 7. Hard-deleting memory / note / message immediately removes them from search (zero stale index!)
        storage.delete_memory(mem.id, purge_disk=True)
        r_after_del = search_all(storage, "8000", scope="memories")
        self.assertEqual(r_after_del["total"], 0)

        storage.delete_notebook_source(src.id)
        r_src_del = search_all(storage, "人类简史", scope="notebooks")
        self.assertEqual(r_src_del["total"], 0)

        storage.delete_notebook_note(note.id)
        r_note_del = search_all(storage, "书单总结", scope="notebooks")
        self.assertEqual(r_note_del["total"], 0)

    def test_search_http_api(self):
        with patch.dict(
            os.environ,
            {"CE_DATA_DIR": str(self.data_dir), "CE_WORKSPACE_DIR": str(self.workspace_dir)},
        ):
            with TestClient(app) as client:
                token = client.get("/").headers["X-CE-Token"]
                headers = {"X-CE-Token": token}
                app.state.storage.create_memory("我住在杭州，喜欢喝龙井茶", category="profile", scope="生活")
                res = client.get("/api/search", params={"q": "龙井", "scope": "all", "sort": "time"}, headers=headers)
                self.assertEqual(res.status_code, 200)
                data = res.json()
                self.assertEqual(data["counts"]["memories"], 1)
                self.assertIn("龙井", data["results"][0]["snippet"])

    def test_issue13_exact_total_count_and_deterministic_pagination_155_matches(self):
        storage = Storage(self.db_path)
        sess = storage.create_session("大数据量搜索分页测试", trust_zone="mock", model=MOCK_MODEL_ID)
        expected_ids: set[str] = set()
        for i in range(155):
            rec = storage.add_message(
                sess.id,
                "user" if i % 2 == 0 else "assistant",
                f"第 {i + 1:03d} 条记录：包含固定关键词 季度复盘目标 以及唯一序号 ITEM_{i:03d}",
                model=MOCK_MODEL_ID,
            )
            expected_ids.add(rec.id)

        # Page 1: MUST report exact total=155 (NEVER truncated to 120!) and return 60 items with has_more=True!
        p1 = search_all(storage, "季度复盘目标", scope="chats", limit=60, offset=0)
        self.assertEqual(p1["total"], 155)
        self.assertEqual(p1["counts"]["messages"], 155)
        self.assertEqual(len(p1["results"]), 60)
        self.assertTrue(p1["has_more"])
        self.assertEqual(p1["next_offset"], 60)

        # Page 2: next 60 items
        p2 = search_all(storage, "季度复盘目标", scope="chats", limit=60, offset=60)
        self.assertEqual(p2["total"], 155)
        self.assertEqual(len(p2["results"]), 60)
        self.assertTrue(p2["has_more"])
        self.assertEqual(p2["next_offset"], 120)

        # Page 3: final 35 items, has_more=False
        p3 = search_all(storage, "季度复盘目标", scope="chats", limit=60, offset=120)
        self.assertEqual(p3["total"], 155)
        self.assertEqual(len(p3["results"]), 35)
        self.assertFalse(p3["has_more"])
        self.assertIsNone(p3["next_offset"])

        # Union across all 3 pages == exact 155 items with ZERO duplicates and ZERO omissions!
        paged_ids = [item["id"] for page in (p1, p2, p3) for item in page["results"]]
        self.assertEqual(len(paged_ids), 155)
        self.assertEqual(len(set(paged_ids)), 155)
        self.assertEqual(set(paged_ids), expected_ids)

        # Verify HTTP /api/search supports offset + exact total cleanly!
        with patch.dict(
            os.environ,
            {"CE_DATA_DIR": str(self.data_dir), "CE_WORKSPACE_DIR": str(self.workspace_dir)},
        ):
            with TestClient(app) as client:
                token = client.get("/").headers["X-CE-Token"]
                headers = {"X-CE-Token": token}
                r = client.get(
                    "/api/search",
                    params={"q": "季度复盘目标", "scope": "chats", "limit": 60, "offset": 120},
                    headers=headers,
                )
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertEqual(body["total"], 155)
                self.assertEqual(len(body["results"]), 35)
                self.assertFalse(body["has_more"])


if __name__ == "__main__":
    unittest.main()
