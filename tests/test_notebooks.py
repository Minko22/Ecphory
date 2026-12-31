from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from apps.assistant.api import app
from christmas_eve.notebooks import STUDIO_PRESETS, select_notebook_context
from christmas_eve.ollama import MOCK_MODEL_ID
from christmas_eve.storage import Storage
from christmas_eve.updater import backup_sqlite_database
from tests.test_documents import _make_docx_bytes, _make_png_bytes, _make_xlsx_bytes


class NotebookUnitTest(unittest.TestCase):
    def test_additive_migration_from_legacy_db_and_non_destructive_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "assistant.db"
            # Simulate an older v0.1.0-alpha SQLite DB without notebook tables or sessions.notebook_id.
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'normal',
                    trust_zone TEXT NOT NULL DEFAULT 'local',
                    model TEXT,
                    workspace_dir TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO sessions VALUES ('old1', '旧对话', 'normal', 'local', 'm1', NULL, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
                """
            )
            conn.commit()
            conn.close()

            storage = Storage(db_path)
            old_sess = storage.get_session("old1")
            self.assertIsNotNone(old_sess)
            self.assertIsNone(old_sess.notebook_id)

            nb = storage.create_notebook("毕业设计", description="资料库", instructions="引用原文")
            nb_sess = storage.create_session("论文讨论", notebook_id=nb.id)
            storage.add_message(nb_sess.id, "user", "帮我梳理文献")

            # Deleting notebook detaches its sessions instead of deleting chat history.
            self.assertTrue(storage.delete_notebook(nb.id))
            kept = storage.get_session(nb_sess.id)
            self.assertIsNotNone(kept)
            self.assertIsNone(kept.notebook_id)
            self.assertEqual(len(storage.list_messages(nb_sess.id)), 1)

    def test_grounded_retrieval_full_vs_retrieved_and_disabled_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            storage = Storage(Path(tmp) / "assistant.db")
            nb = storage.create_notebook("活动策划")
            s1 = storage.add_notebook_source(
                nb.id,
                title="场地指南.md",
                content="# 场地信息\n主会场位于三楼报告厅，可容纳 120 人。",
                kind="text",
            )
            s2 = storage.add_notebook_source(
                nb.id,
                title="预算表.xlsx",
                content="## 工作表：预算\n海报印刷 1280 元，茶歇费用 900 元，总预算上限 5000 元。",
                kind="document",
            )
            s3 = storage.add_notebook_source(
                nb.id,
                title="废弃方案.txt",
                content="秘密口令 SHOULD_NOT_APPEAR_DISABLED",
                kind="text",
                enabled=False,
            )

            # 1. Full mode includes s1 & s2 and excludes disabled s3.
            sources = storage.list_notebook_sources(nb.id)
            full_sel = select_notebook_context(nb, sources, "总预算上限是多少？", char_budget=4000)
            self.assertEqual(full_sel.mode, "full")
            self.assertEqual(len(full_sel.used_sources), 2)
            self.assertIn("[来源1] 场地指南.md", full_sel.formatted_block)
            self.assertIn("[来源2] 预算表.xlsx", full_sel.formatted_block)
            self.assertNotIn("SHOULD_NOT_APPEAR_DISABLED", full_sel.formatted_block)

            # 2. Tight budget triggers heading-aware chunk retrieval finding buried facts.
            long_filler = "\n\n".join(f"## 第 {i} 节\n常规背景介绍内容第 {i} 段。" * 10 for i in range(1, 15))
            long_src = storage.add_notebook_source(
                nb.id,
                title="长手册.pdf",
                content=long_filler + "\n\n## 第 15 节 特殊审批\n超过 3000 元的采购必须由财务总监李明签字确认。",
                kind="document",
            )
            all_sources = storage.list_notebook_sources(nb.id)
            ret_sel = select_notebook_context(nb, all_sources, "超过3000元采购需要谁签字？", char_budget=1800)
            self.assertEqual(ret_sel.mode, "retrieved")
            self.assertIn("财务总监李明", ret_sel.formatted_block)
            self.assertIn("【已启用来源目录】", ret_sel.formatted_block)
            self.assertNotIn("SHOULD_NOT_APPEAR_DISABLED", ret_sel.formatted_block)


class NotebookApiEndToEndTest(unittest.TestCase):
    def test_notebook_full_lifecycle_upload_toggle_chat_notes_promote_and_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_env = {k: os.environ.get(k) for k in ("CE_DATA_DIR", "CE_WORKSPACE_DIR", "CE_SAFE_MODE", "CE_MOCK_DELAY_S")}
            ws_dir = Path(tmp) / "workspace"
            ws_dir.mkdir()
            (ws_dir / "会议纪要.md").write_text("# 例会\n王芳周四提交最终方案。\n", encoding="utf-8")

            os.environ["CE_DATA_DIR"] = tmp
            os.environ["CE_WORKSPACE_DIR"] = str(ws_dir)
            os.environ["CE_SAFE_MODE"] = "0"
            os.environ["CE_MOCK_DELAY_S"] = "0"
            try:
                with TestClient(app, base_url="http://127.0.0.1:8765") as client:
                    home = client.get("/")
                    headers = {"X-CE-Token": home.headers["X-CE-Token"]}

                    # Auth guard check.
                    self.assertEqual(client.get("/api/notebooks").status_code, 403)

                    # Bootstrap includes notebooks & studio_presets.
                    boot = client.get("/api/bootstrap", headers=headers).json()
                    self.assertIn("notebooks", boot)
                    self.assertIn("summary", boot["studio_presets"])

                    # 1. Create a notebook.
                    nb = client.post(
                        "/api/notebooks",
                        headers=headers,
                        json={
                            "title": "秋季招募专题",
                            "description": "汇总预算、方案与通知",
                            "instructions": "请务必标明来源编号",
                        },
                    ).raise_for_status().json()
                    nb_id = nb["id"]

                    # 2. Upload Word .docx and Excel .xlsx into the notebook.
                    docx_bytes = _make_docx_bytes(heading="招募说明", paragraphs=("截止时间为 10 月 15 日，联系人张明。",))
                    r_doc = client.post(
                        f"/api/notebooks/{nb_id}/sources/upload",
                        headers={**headers, "X-CE-Filename": "%E6%8B%9B%E5%8B%9F%E8%AF%B4%E6%98%8E.docx"},
                        content=docx_bytes,
                    )
                    self.assertEqual(r_doc.status_code, 200, r_doc.text)
                    src_docx = r_doc.json()
                    self.assertEqual(src_docx["title"], "招募说明.docx")

                    r_xlsx = client.post(
                        f"/api/notebooks/{nb_id}/sources/upload",
                        headers={**headers, "X-CE-Filename": "%E9%A2%84%E7%AE%97.xlsx"},
                        content=_make_xlsx_bytes(),
                    )
                    self.assertEqual(r_xlsx.status_code, 200, r_xlsx.text)
                    src_xlsx = r_xlsx.json()

                    # Image upload to notebook returns clear 400 guidance.
                    r_img = client.post(
                        f"/api/notebooks/{nb_id}/sources/upload",
                        headers={**headers, "X-CE-Filename": "pic.png"},
                        content=_make_png_bytes(),
                    )
                    self.assertEqual(r_img.status_code, 400)

                    # 3. Add text source & import workspace file.
                    src_txt = client.post(
                        f"/api/notebooks/{nb_id}/sources/text",
                        headers=headers,
                        json={"title": "班群补充通知", "content": "场地改为北楼 204 室。"},
                    ).raise_for_status().json()

                    src_ws = client.post(
                        f"/api/notebooks/{nb_id}/sources/workspace",
                        headers=headers,
                        json={"path": "会议纪要.md"},
                    ).raise_for_status().json()
                    self.assertEqual(src_ws["title"], "会议纪要.md")

                    # Path escape blocked on workspace import.
                    self.assertEqual(
                        client.post(
                            f"/api/notebooks/{nb_id}/sources/workspace",
                            headers=headers,
                            json={"path": "../assistant.db"},
                        ).status_code,
                        400,
                    )

                    # 4. Disable one source and verify grounded chat uses only enabled sources + cites them.
                    client.patch(
                        f"/api/notebooks/{nb_id}/sources/{src_txt['id']}",
                        headers=headers,
                        json={"enabled": False},
                    ).raise_for_status()

                    r_chat = client.post(
                        "/api/harness/chat",
                        headers=headers,
                        json={
                            "model": MOCK_MODEL_ID,
                            "notebook_id": nb_id,
                            "message": STUDIO_PRESETS["summary"]["prompt"],
                        },
                    )
                    self.assertEqual(r_chat.status_code, 200)
                    events = [json.loads(ln) for ln in r_chat.iter_lines() if ln.strip()]
                    answer = "".join(e.get("text", "") for e in events if e.get("type") == "text")
                    done = next(e for e in events if e.get("type") == "done")
                    self.assertEqual(done["status"], "completed")
                    self.assertEqual(done["notebook_id"], nb_id)
                    cited_titles = [s["title"] for s in done["cited_sources"]]
                    self.assertIn("招募说明.docx", cited_titles)
                    self.assertIn("预算.xlsx", cited_titles)
                    self.assertIn("会议纪要.md", cited_titles)
                    self.assertNotIn("班群补充通知", cited_titles)
                    self.assertIn("秋季招募专题", answer)

                    # Check prompt snapshot contains notebook instructions and excludes disabled source.
                    audit = client.get(f"/api/runs/{done['run_id']}", headers=headers).json()
                    snap_str = json.dumps(audit["prompt_snapshot"], ensure_ascii=False)
                    self.assertIn("请务必标明来源编号", snap_str)
                    self.assertIn("10 月 15 日", snap_str)
                    self.assertNotIn("北楼 204 室", snap_str)

                    # 5. Save answer as a Notebook Note, pin it, and promote it to a Source!
                    note = client.post(
                        f"/api/notebooks/{nb_id}/notes",
                        headers=headers,
                        json={
                            "title": "资料总览结论",
                            "content": "核心要点：10 月 15 日截止，印刷预算 1280 元。",
                            "kind": "summary",
                            "pinned": True,
                            "source_message_id": done["message_id"],
                        },
                    ).raise_for_status().json()

                    promoted = client.post(
                        f"/api/notebooks/{nb_id}/notes/{note['id']}/promote",
                        headers=headers,
                    ).raise_for_status().json()
                    self.assertEqual(promoted["kind"], "note")
                    self.assertIn("资料总览结论", promoted["title"])

                    detail = client.get(f"/api/notebooks/{nb_id}", headers=headers).json()
                    self.assertEqual(detail["notebook"]["source_count"], 5)
                    self.assertEqual(detail["notebook"]["enabled_source_count"], 4)
                    self.assertEqual(detail["notebook"]["note_count"], 1)

                    # 6. Verify updater SQLite online backup preserves notebooks, sources, and notes too!
                    backup_path, s_cnt, _ = backup_sqlite_database(
                        Path(tmp) / "assistant.db",
                        previous_version="v0.2.0-alpha",
                        target_version="v0.3.0",
                    )
                    self.assertGreaterEqual(s_cnt, 1)
                    b_store = Storage(backup_path)
                    b_nb = b_store.get_notebook(nb_id)
                    self.assertIsNotNone(b_nb)
                    self.assertEqual(b_nb.source_count, 5)
                    self.assertEqual(b_nb.note_count, 1)

                    # 7. Deleting notebook preserves chat session history!
                    client.delete(f"/api/notebooks/{nb_id}", headers=headers).raise_for_status()
                    sess_after = client.get(f"/api/sessions/{done['session_id']}", headers=headers)
                    self.assertEqual(sess_after.status_code, 200)
                    self.assertIsNone(sess_after.json()["session"]["notebook_id"])
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
