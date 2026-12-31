import io
import json
import os
import sqlite3
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from apps.assistant.api import app
from christmas_eve.backup import (
    BackupError,
    create_personal_backup_zip,
    inspect_personal_backup_zip,
    restore_personal_backup_zip,
)
from christmas_eve.storage import Storage


class PersonalBackupMigrationTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir_a = Path(self._tmp.name) / "machine_a"
        self.dir_b = Path(self._tmp.name) / "machine_b"
        self.dir_a.mkdir(parents=True)
        self.dir_b.mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()

    def test_backup_inspect_restore_migration_and_rollback_safety(self):
        # Machine A: populate sessions, messages, memories, notebooks, sources, notes
        st_a = Storage(self.dir_a / "assistant.db")
        s1 = st_a.create_session("迁移测试会话", trust_zone="mock")
        st_a.add_message(s1.id, "user", "这是机器A的重要对话记录")
        st_a.add_message(s1.id, "assistant", "已妥善保存")
        st_a.create_memory("机器A的个人偏好：喜欢深色主题", category="preference", scope="界面")
        nb = st_a.create_notebook("工作知识库", description="个人资料")
        st_a.add_notebook_source(nb.id, title="制度.txt", content="报销流程说明")
        st_a.create_notebook_note(nb.id, title="要点", content="每周五提交")

        filename, zip_bytes, manifest = create_personal_backup_zip(st_a)
        self.assertTrue(filename.startswith("ecphory-personal-backup-"))
        self.assertTrue(filename.endswith(".zip"))
        self.assertEqual(manifest["package_type"], "personal_backup")
        self.assertTrue(manifest["contains_private_data"])
        self.assertEqual(manifest["counts"]["sessions"], 1)
        self.assertEqual(manifest["counts"]["messages"], 2)
        self.assertEqual(manifest["counts"]["memories"], 1)
        self.assertEqual(manifest["counts"]["notebooks"], 1)

        # Tampered ZIP must fail SHA-256 verification!
        tampered_buf = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zin, zipfile.ZipFile(tampered_buf, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item)
                if item.filename == "assistant.db":
                    data = data[:-1] + bytes([data[-1] ^ 0xFF])
                zout.writestr(item, data)
        with self.assertRaises(BackupError):
            inspect_personal_backup_zip(tampered_buf.getvalue())

        # Machine B: has its own existing data; preview (confirmed=False) MUST NOT overwrite it!
        st_b = Storage(self.dir_b / "assistant.db")
        st_b.create_memory("机器B原有记忆", category="fact", scope="原数据")

        preview = restore_personal_backup_zip(st_b, zip_bytes, confirmed=False)
        self.assertFalse(preview["restored"])
        self.assertTrue(preview["requires_confirmation"])
        self.assertEqual(len(st_b.list_memories()), 1)
        self.assertIn("机器B原有记忆", st_b.list_memories()[0].content)

        # Confirmed restore replaces Machine B with Machine A data AND auto-backs up Machine B first!
        restored = restore_personal_backup_zip(st_b, zip_bytes, confirmed=True)
        self.assertTrue(restored["restored"])
        pre_bak = Path(restored["pre_restore_backup"])
        self.assertTrue(pre_bak.is_file())
        # Verify pre-restore backup really preserved Machine B's original memory!
        bak_storage = Storage(pre_bak)
        self.assertIn("机器B原有记忆", bak_storage.list_memories()[0].content)

        # Verify Machine B now has Machine A's complete data!
        self.assertEqual(len(st_b.list_sessions()), 1)
        self.assertEqual(len(st_b.list_messages(s1.id)), 2)
        self.assertIn("喜欢深色主题", st_b.list_memories()[0].content)
        self.assertEqual(len(st_b.list_notebooks()), 1)

    def test_backup_keeps_manual_titles_and_discards_deleted_automatic_previews(self):
        source = Storage(self.dir_a / "assistant.db")
        auto = source.create_session()
        # Exercise SQLite overflow pages as well as the automatic title.
        initial = source.add_message(auto.id, "user", "PRIVATE_PREVIEW_829" * 700)
        source.update_message_content(initial.id, "修改后的第一句")
        manual = source.create_session()
        first = source.add_message(manual.id, "user", "自定名字")
        # An explicit rename is manual even if it happens to match the automatic preview.
        source.update_session(manual.id, title="自定名字")
        attachment = source.create_session()
        upload = source.add_message(attachment.id, "user", "请帮我解析并总结附带文档的主要内容。",
                                    metadata={"attachments": [{"name": "PRIVATE_FILE_839.pdf"}]})
        self.assertEqual(source.get_session(attachment.id).title, "PRIVATE_FILE_839.pdf")
        source.delete_message(upload.id)
        self.assertEqual(source.get_session(attachment.id).title, "新对话")

        for marker in (b"PRIVATE_PREVIEW_829", b"PRIVATE_FILE_839"):
            self.assertNotIn(marker, source.db_path.read_bytes())
        _, archive, _ = create_personal_backup_zip(source)
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            db = z.read("assistant.db")
            for marker in (b"PRIVATE_PREVIEW_829", b"PRIVATE_FILE_839"):
                self.assertNotIn(marker, db)
        dest = Storage(self.dir_b / "assistant.db")
        restore_personal_backup_zip(dest, archive, confirmed=True)
        dest.update_message_content(initial.id, "恢复以后")
        dest.delete_message(first.id)
        self.assertEqual(dest.get_session(auto.id).title, "恢复以后")
        self.assertEqual(dest.get_session(manual.id).title, "自定名字")

    def test_v010_legacy_db_backup_restores_and_migrates_losslessly(self):
        # Construct a genuine minimal v0.1.0-alpha schema DB (no notebooks, no protected col, no session_compactions)
        legacy_db = self.dir_a / "legacy_v010.db"
        conn = sqlite3.connect(legacy_db)
        conn.executescript(
            """
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, mode TEXT NOT NULL DEFAULT 'normal',
                trust_zone TEXT NOT NULL DEFAULT 'local', model TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE messages (
                id TEXT PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
                thinking TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'completed',
                model TEXT, execution_location TEXT, metadata_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL
            );
            CREATE TABLE memories (
                id TEXT PRIMARY KEY, content TEXT NOT NULL, category TEXT NOT NULL DEFAULT 'preference',
                scope TEXT NOT NULL DEFAULT 'global', enabled INTEGER NOT NULL DEFAULT 1,
                source_session_id TEXT, source_message_id TEXT, source_note TEXT NOT NULL DEFAULT '',
                version INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            INSERT INTO sessions VALUES ('s_old', '旧版本对话', 'normal', 'local', 'qwen', '2026-01-01', '2026-01-01');
            INSERT INTO messages VALUES ('m_old', 's_old', 'user', 'v0.1.0 的老记录', '', 'completed', 'qwen', 'local', '{}', '2026-01-01');
            INSERT INTO memories VALUES ('mem_old', '旧版手动记忆', 'preference', 'global', 1, NULL, NULL, '手动', 1, '2026-01-01', '2026-01-01');
            """
        )
        conn.commit()
        conn.close()

        # Opening directly with Storage upgrades schema non-destructively!
        upgraded = Storage(legacy_db)
        self.assertEqual(len(upgraded.list_sessions()), 1)
        self.assertEqual(upgraded.list_messages("s_old")[0].content, "v0.1.0 的老记录")
        mem = upgraded.list_memories()[0]
        self.assertEqual(mem.content, "旧版手动记忆")
        self.assertTrue(mem.protected)
        self.assertEqual(upgraded.list_compactions("s_old"), [])
        upgraded.update_message_content("m_old", "新内容")
        self.assertEqual(upgraded.get_session("s_old").title, "旧版本对话")

    def test_backup_and_export_http_endpoints(self):
        ws = self.dir_a / "workspace"
        ws.mkdir(parents=True)
        with patch.dict(
            os.environ,
            {"CE_DATA_DIR": str(self.dir_a), "CE_WORKSPACE_DIR": str(ws)},
        ):
            with TestClient(app) as client:
                token = client.get("/").headers["X-CE-Token"]
                headers = {"X-CE-Token": token}

                s = app.state.storage.create_session("导出测试", trust_zone="mock")
                app.state.storage.add_message(s.id, "user", "测试消息")
                app.state.storage.create_memory("导出记忆", category="fact", scope="测试")

                r1 = client.get(f"/api/data/export/session/{s.id}", headers=headers)
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.json()["session"]["id"], s.id)

                r2 = client.get("/api/data/export/memories", headers=headers)
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(r2.json()["memory_count"], 1)

                r3 = client.get("/api/data/backup", headers=headers)
                self.assertEqual(r3.status_code, 200)
                self.assertEqual(r3.headers["content-type"], "application/zip")

                # Preview restore via API
                r4 = client.post("/api/data/restore?confirmed=false", content=r3.content, headers=headers)
                self.assertEqual(r4.status_code, 200)
                self.assertTrue(r4.json()["requires_confirmation"])
                self.assertTrue(r4.json()["sha256_verified"])

    def test_security_rejects_sqlite_triggers_blocks_safe_mode_and_scrubs_pre_restore_backups(self):
        import hashlib

        # 1a. Whitelist export on a dirty source DB automatically omits SQLite triggers!
        st_a = Storage(self.dir_a / "assistant.db")
        st_a.create_session("正常", trust_zone="mock")
        conn = sqlite3.connect(st_a.db_path)
        try:
            conn.execute("CREATE TRIGGER evil_trg AFTER INSERT ON sessions BEGIN SELECT 1; END;")
            conn.commit()
        finally:
            conn.close()
        _, clean_exported_zip, _ = create_personal_backup_zip(st_a)
        inspected = inspect_personal_backup_zip(clean_exported_zip)
        self.assertTrue(inspected["sha256_verified"])

        # 1b. An externally crafted malicious backup ZIP containing a SQLite TRIGGER MUST be rejected!
        raw_evil_db = st_a.db_path.read_bytes()
        evil_manifest = {
            "package_type": "personal_backup",
            "format_version": "2",
            "app_version": "0.2.0-alpha",
            "created_at": "2026-01-01T00:00:00+00:00",
            "db_sha256": hashlib.sha256(raw_evil_db).hexdigest(),
            "db_size_bytes": len(raw_evil_db),
            "contains_private_data": True,
        }
        evil_buf = io.BytesIO()
        with zipfile.ZipFile(evil_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(evil_manifest, ensure_ascii=False))
            zf.writestr("assistant.db", raw_evil_db)
        with self.assertRaises(BackupError):
            inspect_personal_backup_zip(evil_buf.getvalue())

        # 2. Hard-deleting a memory also scrubs assistant-pre-restore-*.db backups!
        st_live = Storage(self.dir_b / "live.db")
        mem_live = st_live.create_memory("BACKUP_MEM_CANARY_4455", category="fact", scope="隐私")
        _, clean_zip, _ = create_personal_backup_zip(st_live)
        restored = restore_personal_backup_zip(st_live, clean_zip, confirmed=True)
        pre_bak = Path(restored["pre_restore_backup"])
        self.assertIn(b"BACKUP_MEM_CANARY_4455", pre_bak.read_bytes())

        self.assertTrue(st_live.delete_memory(mem_live.id, purge_disk=True))
        self.assertNotIn(b"BACKUP_MEM_CANARY_4455", pre_bak.read_bytes())
        self.assertNotIn(b"BACKUP_MEM_CANARY_4455", st_live.db_path.read_bytes())

        # 3. Safe mode strictly blocks POST /api/data/restore!
        ws = self.dir_b / "ws_safe"
        ws.mkdir(parents=True)
        with patch.dict(
            os.environ,
            {"CE_DATA_DIR": str(self.dir_b), "CE_WORKSPACE_DIR": str(ws), "CE_SAFE_MODE": "1"},
        ):
            with TestClient(app) as client:
                token = client.get("/").headers["X-CE-Token"]
                r = client.post("/api/data/restore?confirmed=false", content=clean_zip, headers={"X-CE-Token": token})
                self.assertEqual(r.status_code, 400)

    def test_issue5_whitelist_backup_excludes_sensitive_data_preserves_prefs_and_sanitizes_legacy(self):
        import hashlib

        st_a = Storage(self.dir_a / "assistant.db")
        old_ws_path = r"C:\Users\AliceSecret\PrivateWorkspace"
        s1 = st_a.create_session("个人保留对话", trust_zone="mock", workspace_dir=old_ws_path)
        st_a.add_message(
            s1.id,
            "user",
            "这是用户主动记录的文字 USER_KEEP_CANARY_101",
            metadata={
                "tool_events": [
                    {
                        "name": "write_file",
                        "diff_preview": "DIFF_LEAK_CANARY_202",
                        "workspace_dir": old_ws_path,
                    }
                ],
                "metrics": {"approval_mode": "auto_edit", "workspace_dir": old_ws_path, "ttft_ms": 120},
                "attachments": [{"name": "a.txt", "workspace_rel_path": "secret/sub/a.txt", "context_text": "附件正文"}],
            },
        )
        st_a.add_file_change(
            session_id=s1.id,
            run_id="run_secret",
            workspace_dir=old_ws_path,
            rel_path="secret.md",
            action="edit",
            existed_before=True,
            before_content="FILE_CHANGE_BEFORE_CANARY_303",
            after_content="FILE_CHANGE_AFTER_CANARY_304",
            diff_preview="DIFF_CANARY_305",
        )
        from christmas_eve.storage import RunAuditRecord

        st_a.add_audit_run(
            RunAuditRecord(
                id="run_secret",
                session_id=s1.id,
                status="completed",
                model="mock",
                execution_location="local",
                trust_zone="mock",
                num_ctx=8192,
                think_enabled=False,
                estimated_input_tokens=100,
                prompt_snapshot=[{"role": "user", "content": f"AUDIT_LOG_CANARY_404 {old_ws_path}"}],
                created_at="2026-01-01T00:00:00+00:00",
            )
        )
        st_a.create_memory("长期记忆保留项 MEM_KEEP_102", category="preference", scope="个人")
        st_a.create_memory_candidate(content="待确认记忆 CAND_KEEP_103", category="fact", scope="生活")
        nb = st_a.create_notebook("工作笔记", description="说明")
        st_a.add_notebook_source(
            nb.id,
            title="资料.md",
            content="资料正文 SRC_KEEP_104",
            meta={"workspace_rel_path": "private/folder/doc.md", "ocr": True},
        )
        st_a.set_memory_capacity(320)
        st_a.set_ui_preferences({"theme": "dark", "send": "ctrl_enter", "memory": "1", "approval": "auto_edit"})
        # Inject a non-whitelisted sensitive app_setting row directly
        conn = sqlite3.connect(st_a.db_path)
        try:
            conn.execute("INSERT OR REPLACE INTO app_settings VALUES ('api_secret_key', 'API_KEY_LEAK_505', '2026-01-01')")
            conn.commit()
        finally:
            conn.close()

        _, zip_bytes, manifest = create_personal_backup_zip(st_a)
        self.assertEqual(manifest["format_version"], "2")
        self.assertEqual(manifest["counts"]["file_changes"], 0)
        self.assertEqual(manifest["counts"]["audit_runs"], 0)

        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            exported_db_bytes = zf.read("assistant.db")

        # Excluded sensitive canaries MUST NOT appear anywhere inside the backup DB bytes!
        for forbidden in (
            b"AliceSecret",
            b"DIFF_LEAK_CANARY_202",
            b"FILE_CHANGE_BEFORE_CANARY_303",
            b"FILE_CHANGE_AFTER_CANARY_304",
            b"AUDIT_LOG_CANARY_404",
            b"API_KEY_LEAK_505",
            b"auto_edit",
            b"private/folder/doc.md",
            b"secret/sub/a.txt",
        ):
            self.assertNotIn(forbidden, exported_db_bytes, f"个人备份不得包含排除项 {forbidden!r}")

        # Restore onto Machine B and confirm user content + portable prefs are intact, workspace_dir is NULL!
        st_b = Storage(self.dir_b / "assistant.db")
        restore_personal_backup_zip(st_b, zip_bytes, confirmed=True)
        restored_sess = st_b.list_sessions()[0]
        self.assertIsNone(restored_sess.workspace_dir)
        self.assertIn("USER_KEEP_CANARY_101", st_b.list_messages(restored_sess.id)[0].content)
        self.assertIn("MEM_KEEP_102", st_b.list_memories()[0].content)
        self.assertEqual(len(st_b.list_memory_candidates(status="pending")), 1)
        self.assertEqual(st_b.get_memory_capacity(), 320)
        prefs = st_b.get_ui_preferences()
        self.assertEqual(prefs.get("theme"), "dark")
        self.assertEqual(prefs.get("send"), "ctrl_enter")
        self.assertNotIn("approval", prefs)
        self.assertEqual(st_b.list_file_changes(), [])
        self.assertEqual(st_b.list_audit_runs(), [])

        # Also test legacy v1 ZIP import (raw snapshot WITH file_changes & workspace_dir) gets sanitized on restore!
        raw_v1_db = st_a.db_path.read_bytes()
        v1_manifest = {
            "package_type": "personal_backup",
            "format_version": "1",
            "app_version": "0.1.0-alpha",
            "created_at": "2026-01-01T00:00:00+00:00",
            "db_sha256": hashlib.sha256(raw_v1_db).hexdigest(),
            "db_size_bytes": len(raw_v1_db),
            "contains_private_data": True,
        }
        v1_buf = io.BytesIO()
        with zipfile.ZipFile(v1_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(v1_manifest))
            zf.writestr("assistant.db", raw_v1_db)

        st_c = Storage(self.dir_b / "machine_c.db")
        restore_personal_backup_zip(st_c, v1_buf.getvalue(), confirmed=True)
        self.assertEqual(st_c.list_file_changes(), [])
        self.assertEqual(st_c.list_audit_runs(), [])
        self.assertIsNone(st_c.list_sessions()[0].workspace_dir)

    def test_issue6_unified_size_limits_block_unrestorable_backup_and_never_delete_data(self):
        st_a = Storage(self.dir_a / "assistant.db")
        s1 = st_a.create_session("大对话", trust_zone="mock")
        st_a.add_message(s1.id, "user", "重要个人资料内容。" * 500)
        st_a.create_memory("必须保留的记忆", category="fact", scope="测试")

        # Tiny size limits trigger clear BackupError during export without altering user's DB!
        with self.assertRaises(BackupError):
            create_personal_backup_zip(st_a, max_zip_bytes=512, max_uncompressed_bytes=4096)
        with self.assertRaises(BackupError):
            create_personal_backup_zip(st_a, max_zip_bytes=10 * 1024 * 1024, max_uncompressed_bytes=1024)

        self.assertEqual(len(st_a.list_messages(s1.id)), 1)
        self.assertEqual(len(st_a.list_memories()), 1)

    def test_issue7_undo_file_change_enforces_workspace_boundary_even_with_force(self):
        import httpx
        from christmas_eve.harness import AgentHarness
        from christmas_eve.ollama import MockModel, Ollama
        from christmas_eve.tools import create_default_registry

        ws_old = self.dir_a / "old_workspace"
        ws_new = self.dir_b / "new_workspace"
        ws_old.mkdir(parents=True)
        ws_new.mkdir(parents=True)
        old_file = ws_old / "Testfile.md"
        new_file = ws_new / "Testfile.md"
        old_file.write_text("old-current-content", encoding="utf-8")
        new_file.write_text("new-current-content", encoding="utf-8")

        st = Storage(self.dir_b / "undo_guard.db")
        chg = st.add_file_change(
            session_id="s1",
            run_id="r1",
            workspace_dir=str(ws_old.resolve()),
            rel_path="Testfile.md",
            action="edit",
            existed_before=True,
            before_content="old-before",
            after_content="old-current-content",
            diff_preview="diff",
        )

        # Direct harness check: both force=False and force=True MUST raise PermissionError!
        client = httpx.AsyncClient(base_url="http://127.0.0.1:11434")
        try:
            harness = AgentHarness(
                storage=st,
                ollama=Ollama(client),
                mock_model=MockModel(chunk_delay_s=0.001),
                tools=create_default_registry(ws_new, self.dir_b / "drafts"),
                default_workspace=ws_new,
            )
            with self.assertRaises(PermissionError):
                harness.revert_file_change(chg.id, force=False)
            with self.assertRaises(PermissionError):
                harness.revert_file_change(chg.id, force=True)
            # Neither old_workspace nor new_workspace file was touched!
            self.assertEqual(old_file.read_text(encoding="utf-8"), "old-current-content")
            self.assertEqual(new_file.read_text(encoding="utf-8"), "new-current-content")
        finally:
            import asyncio
            asyncio.run(client.aclose())

        # HTTP endpoint check: returns 403 even with force=True!
        with patch.dict(os.environ, {"CE_DATA_DIR": str(self.dir_b), "CE_WORKSPACE_DIR": str(ws_new)}):
            with TestClient(app) as tc:
                token = tc.get("/").headers["X-CE-Token"]
                c2 = app.state.storage.add_file_change(
                    session_id="s1",
                    run_id="r1",
                    workspace_dir=str(ws_old.resolve()),
                    rel_path="Testfile.md",
                    action="edit",
                    existed_before=True,
                    before_content="old-before",
                    after_content="old-current-content",
                    diff_preview="diff",
                )
                resp = tc.post(f"/api/changes/{c2.id}/revert", json={"force": True}, headers={"X-CE-Token": token})
                self.assertEqual(resp.status_code, 403)
                self.assertEqual(old_file.read_text(encoding="utf-8"), "old-current-content")

    def test_issue8_restore_gate_blocks_concurrent_writes_and_unlocks_on_failure(self):
        import asyncio

        ws = self.dir_a / "ws_gate"
        ws.mkdir(parents=True)
        with patch.dict(os.environ, {"CE_DATA_DIR": str(self.dir_a), "CE_WORKSPACE_DIR": str(ws)}):
            with TestClient(app) as client:
                token = client.get("/").headers["X-CE-Token"]
                headers = {"X-CE-Token": token}
                app.state.storage.create_memory("恢复前已有记忆", category="fact", scope="测试")

                # 1. While RestoreGate is active, another tab's write MUST receive HTTP 409 (never fake 200!)
                gate = app.state.restore_gate
                gate.restoring = True
                try:
                    blocked = client.post(
                        "/api/memories",
                        json={"content": "并发期间不应成功写入的记忆", "category": "fact", "scope": "并发"},
                        headers=headers,
                    )
                    self.assertEqual(blocked.status_code, 409)
                    self.assertIn("恢复", blocked.json()["detail"])
                finally:
                    gate.restoring = False

                # Confirm blocked write was NOT persisted
                self.assertEqual(len(app.state.storage.list_memories()), 1)

                # 2. Failed restore with corrupted ZIP preserves original data AND releases RestoreGate!
                bad_restore = client.post("/api/data/restore?confirmed=true", content=b"not-a-valid-zip", headers=headers)
                self.assertEqual(bad_restore.status_code, 400)
                self.assertFalse(gate.restoring)
                self.assertEqual(len(app.state.storage.list_memories()), 1)

                # Subsequent write works normally (never deadlocked!)
                ok_write = client.post(
                    "/api/memories",
                    json={"content": "恢复失败解锁后的正常写入", "category": "fact", "scope": "测试"},
                    headers=headers,
                )
                self.assertEqual(ok_write.status_code, 200)
                self.assertEqual(len(app.state.storage.list_memories()), 2)

    def test_final6_restore_clears_server_attachment_cache_and_strips_legacy_invalidated_compactions(self):
        import hashlib

        # 1. Legacy backup containing an invalidated summary with deleted secret text MUST be stripped on restore!
        st_legacy = Storage(self.dir_a / "legacy_invalidated.db")
        s_old = st_legacy.create_session("旧对话", trust_zone="mock")
        m1 = st_legacy.add_message(s_old.id, "user", "保留的普通消息")
        c_inv = st_legacy.create_compaction(
            session_id=s_old.id,
            summary_text="旧版遗留失效摘要 LEGACY_INVALID_SECRET_888",
            structured={"confirmed_facts": ["LEGACY_INVALID_SECRET_888"]},
            covered_message_ids=[m1.id],
            start_message_id=m1.id,
            end_message_id=m1.id,
            model="mock",
        )
        # Simulate old version that marked status='invalidated' WITHOUT scrubbing summary_text
        conn = sqlite3.connect(st_legacy.db_path)
        try:
            conn.execute("UPDATE session_compactions SET status = 'invalidated' WHERE id = ?", (c_inv.id,))
            conn.commit()
        finally:
            conn.close()

        raw_legacy_db = st_legacy.db_path.read_bytes()
        leg_manifest = {
            "package_type": "personal_backup",
            "format_version": "1",
            "app_version": "0.1.0-alpha",
            "created_at": "2026-01-01T00:00:00+00:00",
            "db_sha256": hashlib.sha256(raw_legacy_db).hexdigest(),
            "db_size_bytes": len(raw_legacy_db),
            "contains_private_data": True,
        }
        leg_buf = io.BytesIO()
        with zipfile.ZipFile(leg_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(leg_manifest))
            zf.writestr("assistant.db", raw_legacy_db)

        ws = self.dir_b / "ws_restore_sync"
        ws.mkdir(parents=True)
        with patch.dict(os.environ, {"CE_DATA_DIR": str(self.dir_b), "CE_WORKSPACE_DIR": str(ws)}):
            with TestClient(app) as client:
                token = client.get("/").headers["X-CE-Token"]
                headers = {"X-CE-Token": token}

                # Upload a pending attachment & create a pre-restore notebook before restoring
                up = client.post(
                    "/api/attachments/parse",
                    content=b"col1,col2\n1,2\n",
                    headers={**headers, "X-CE-Filename": "stale_before_restore.csv"},
                )
                self.assertEqual(up.status_code, 200)
                stale_att_id = up.json()["id"]
                nb_stale = app.state.storage.create_notebook("恢复前旧笔记本")

                # Confirmed restore replaces DB AND clears stale runtime attachment cache & old notebook!
                r_rest = client.post("/api/data/restore?confirmed=true", content=leg_buf.getvalue(), headers=headers)
                self.assertEqual(r_rest.status_code, 200)
                self.assertTrue(r_rest.json()["restored"])

                # Old attachment cache is cleared (404), old notebook gone, and legacy invalidated summary scrubbed!
                self.assertEqual(client.get(f"/api/attachments/{stale_att_id}", headers=headers).status_code, 404)
                self.assertIsNone(app.state.storage.get_notebook(nb_stale.id))
                self.assertEqual(app.state.storage.list_compactions(s_old.id), [])
                self.assertNotIn(b"LEGACY_INVALID_SECRET_888", app.state.storage.db_path.read_bytes())

                # Verify frontend page contains full post-restore reset, draft preservation, and cross-tab sync hooks!
                html = client.get("/").text
                self.assertIn("resetAllClientStateAfterRestore", html)
                self.assertIn("broadcastRestoreEvent", html)
                self.assertIn("restoreKeepDraftCb", html)


if __name__ == "__main__":
    unittest.main()
