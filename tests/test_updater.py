from __future__ import annotations

import hashlib
import io
import os
import sqlite3
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import httpx
from fastapi.testclient import TestClient

from apps.assistant.api import app
from christmas_eve.storage import Storage
from christmas_eve.updater import (
    MAX_DB_BACKUPS,
    UpdateError,
    Updater,
    apply_files_atomically,
    backup_sqlite_database,
    extract_expected_sha256,
    is_newer_version,
    parse_semver,
    validate_and_extract_release_zip,
)


def _make_release_zip(
    *,
    version_text: str = 'APP_VERSION = "0.3.0"\nUPDATE_REPO = "Minko22/Ecphory"\nRESTART_EXIT_CODE = 42\n',
    extra_files: dict[str, bytes] | None = None,
    prefix: str = "Ecphory/",
    launcher_text: str = "@echo off\necho v0.3.0\n",
    requirements_text: str = "fastapi==0.141.1\n",
) -> bytes:
    base_files: dict[str, bytes] = {
        "apps/assistant/api.py": b"# updated api v0.3.0\n",
        "apps/assistant/index.html": b"<!doctype html><title>Ecphory 0.3.0</title>\n",
        "christmas_eve/harness.py": b"# updated harness v0.3.0\n",
        "christmas_eve/storage.py": b"# updated storage v0.3.0\n",
        "christmas_eve/version.py": version_text.encode("utf-8"),
        "requirements.txt": requirements_text.encode("utf-8"),
        "启动助手.cmd": launcher_text.encode("utf-8"),
    }
    if extra_files:
        base_files.update(extra_files)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel, data in base_files.items():
            zf.writestr(prefix + rel, data)
    return buf.getvalue()


class UpdaterUnitTest(unittest.TestCase):
    def test_semver_comparison_and_sha256_extraction(self):
        self.assertTrue(is_newer_version("v0.2.0-alpha", "v0.1.0-alpha"))
        self.assertTrue(is_newer_version("v0.1.0", "v0.1.0-alpha"))
        self.assertTrue(is_newer_version("v0.1.0-beta", "v0.1.0-alpha"))
        self.assertTrue(is_newer_version("0.1.0-alpha.2", "0.1.0-alpha.1"))
        self.assertFalse(is_newer_version("v0.1.0-alpha", "v0.2.0-alpha"))
        self.assertFalse(is_newer_version("v0.2.0-alpha", "0.2.0-alpha"))
        self.assertEqual(parse_semver("v1.2.3"), parse_semver("1.2.3"))

        sha = "3b0b2988c00ac8a873a496aefbac9241f2fb729c0c54061e62db707062197c59"
        self.assertEqual(extract_expected_sha256({"digest": f"sha256:{sha.upper()}"}, ""), sha)
        body = f"**Ecphory.zip SHA-256**  \r\n`{sha}`"
        self.assertEqual(extract_expected_sha256({}, body), sha)

    def test_release_zip_security_validation_protects_data_and_rejects_malicious_archives(self):
        valid = validate_and_extract_release_zip(_make_release_zip())
        self.assertIn("christmas_eve/version.py", valid)

        # Reject any attempt to touch data/, .venv/, .git/, or .db/.env files.
        for forbidden_path in (
            "data/assistant.db",
            "data/workspace/note.md",
            ".venv/pyvenv.cfg",
            ".git/config",
            ".env",
            "evil.sqlite3",
            "../outside.py",
        ):
            bad_zip = _make_release_zip(extra_files={forbidden_path: b"overwrite attempt"})
            with self.assertRaises(UpdateError, msg=f"Should reject {forbidden_path}"):
                validate_and_extract_release_zip(bad_zip)

        # Reject binary/NUL or SQLite files disguised as .py.
        bin_zip = _make_release_zip(extra_files={"christmas_eve/evil.py": b"SQLite format 3\x00bad"})
        with self.assertRaisesRegex(UpdateError, "二进制|数据库"):
            validate_and_extract_release_zip(bin_zip)

        # Reject symlink entries inside ZIP.
        sym_buf = io.BytesIO()
        with zipfile.ZipFile(sym_buf, "w") as zf:
            for rel, data in valid.items():
                zf.writestr("Ecphory/" + rel, data)
            zi = zipfile.ZipInfo("Ecphory/link.py")
            zi.external_attr = (0o120777 << 16)
            zf.writestr(zi, b"/etc/passwd")
        with self.assertRaisesRegex(UpdateError, "符号链接"):
            validate_and_extract_release_zip(sym_buf.getvalue())

        # Reject incomplete ZIP missing core files.
        incomplete = io.BytesIO()
        with zipfile.ZipFile(incomplete, "w") as zf:
            zf.writestr("Ecphory/README.md", b"hi")
        with self.assertRaisesRegex(UpdateError, "缺少核心文件"):
            validate_and_extract_release_zip(incomplete.getvalue())

    def test_forget_cleans_older_backup_without_losing_other_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "assistant.db"
            store = Storage(db)
            session = store.create_session("保留对话")
            keep = store.create_memory("KEEP_TEST_DATA", category="fact", scope="global")
            forget = store.create_memory("REMOVE_OLD_DATA", category="fact", scope="global")
            first, *_ = backup_sqlite_database(db, previous_version="v1", target_version="v2")
            store.update_memory(forget.id, content="REMOVE_NEW_DATA")
            second, *_ = backup_sqlite_database(db, previous_version="v2", target_version="v3")
            other = first.with_name("manual.db")
            other.write_bytes(first.read_bytes())
            self.assertTrue(store.delete_memory(forget.id))
            for path in (db, first, second):
                self.assertNotIn(b"REMOVE_OLD_DATA", path.read_bytes())
                self.assertNotIn(b"REMOVE_NEW_DATA", path.read_bytes())
                self.assertIsNotNone(Storage(path).get_memory(keep.id))
                self.assertIsNotNone(Storage(path).get_session(session.id))
            self.assertIn(b"REMOVE_OLD_DATA", other.read_bytes())

    def test_sqlite_online_backup_preserves_chats_memories_and_prunes_old_backups(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "data" / "assistant.db"
            storage = Storage(db_path)
            sess = storage.create_session("重要项目讨论")
            storage.add_message(sess.id, "user", "请记住我喜欢先给结论")
            storage.add_message(sess.id, "assistant", "好的，先给结论。")
            mem = storage.create_memory("回答先给结论再分步", category="preference", scope="global")

            backup_path, s_cnt, m_cnt = backup_sqlite_database(
                db_path,
                previous_version="v0.1.0-alpha",
                target_version="v0.2.0-alpha",
            )
            self.assertTrue(backup_path.is_file())
            self.assertEqual(s_cnt, 1)
            self.assertEqual(m_cnt, 1)

            # Verify backup DB independently contains the exact chats and memories.
            b_storage = Storage(backup_path)
            self.assertEqual(len(b_storage.list_sessions()), 1)
            self.assertEqual(b_storage.list_messages(sess.id)[0].content, "请记住我喜欢先给结论")
            self.assertEqual(b_storage.get_memory(mem.id).content, "回答先给结论再分步")

            # Verify old backups beyond MAX_DB_BACKUPS are pruned.
            backup_dir = db_path.parent / "backups"
            for idx in range(MAX_DB_BACKUPS + 3):
                p = backup_dir / f"assistant-pre-update-v0.{idx}-to-v0.{idx + 1}-2026010{idx}-000000.db"
                p.write_bytes(backup_path.read_bytes())
                os.utime(p, (1_700_000_000 + idx, 1_700_000_000 + idx))
            backup_sqlite_database(db_path, previous_version="v0.8", target_version="v0.9")
            remaining = list(backup_dir.glob("assistant-pre-update-*.db"))
            self.assertLessEqual(len(remaining), MAX_DB_BACKUPS)

    def test_atomic_apply_rolls_back_cleanly_on_error_and_defers_running_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "apps/assistant").mkdir(parents=True)
            (root / "christmas_eve").mkdir(parents=True)
            (root / "apps/assistant/api.py").write_text("# old api\n", encoding="utf-8")
            (root / "christmas_eve/harness.py").write_text("# old harness\n", encoding="utf-8")
            (root / "启动助手.cmd").write_text("@echo off\necho old\n", encoding="utf-8")

            # 1. Deferred launcher update leaves running 启动助手.cmd untouched and writes 启动助手.cmd.new.
            files = {
                "apps/assistant/api.py": b"# new api\n",
                "启动助手.cmd": b"@echo off\necho new\n",
            }
            cnt, deferred = apply_files_atomically(root, files, defer_running_launcher=True)
            self.assertEqual(cnt, 2)
            self.assertTrue(deferred)
            self.assertEqual((root / "启动助手.cmd").read_text(encoding="utf-8"), "@echo off\necho old\n")
            self.assertEqual((root / "启动助手.cmd.new").read_text(encoding="utf-8"), "@echo off\necho new\n")
            self.assertEqual((root / "apps/assistant/api.py").read_text(encoding="utf-8"), "# new api\n")

            # 2. Failure mid-transaction rolls back EVERY modified & newly created file.
            real_replace = os.replace
            calls = {"n": 0}

            def flaky_replace(src, dst):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise PermissionError("simulated file lock")
                return real_replace(src, dst)

            batch = {
                "christmas_eve/harness.py": b"# broken partial update\n",
                "christmas_eve/new_mod.py": b"# should not persist\n",
            }
            with mock.patch("os.replace", side_effect=flaky_replace):
                with self.assertRaisesRegex(UpdateError, "已自动回滚"):
                    apply_files_atomically(root, batch)

            self.assertEqual((root / "christmas_eve/harness.py").read_text(encoding="utf-8"), "# old harness\n")
            self.assertFalse((root / "christmas_eve/new_mod.py").exists())


class UpdaterAsyncAndApiTest(unittest.IsolatedAsyncioTestCase):
    async def test_end_to_end_check_verify_upgrade_preserves_all_chats_memories_and_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Seed an existing v0.1.0-alpha installation with user chats, memories, and workspace docs.
            (root / "apps/assistant").mkdir(parents=True)
            (root / "christmas_eve").mkdir(parents=True)
            (root / "data/workspace").mkdir(parents=True)
            (root / "apps/assistant/api.py").write_text("# old v0.1.0-alpha\n", encoding="utf-8")
            (root / "requirements.txt").write_text("fastapi==0.141.1\n", encoding="utf-8")
            (root / "data/workspace/我的笔记.md").write_text("# 个人笔记\n绝不能丢失的内容\n", encoding="utf-8")

            db_path = root / "data/assistant.db"
            storage = Storage(db_path)
            sess = storage.create_session("我的历史对话")
            storage.add_message(sess.id, "user", "帮我记一下预算上限 5000")
            storage.add_message(sess.id, "assistant", "好的，已记住预算上限 5000。")
            mem = storage.create_memory("我的沟通偏好是先说结论", category="preference", scope="global")

            zip_bytes = _make_release_zip(requirements_text="fastapi==0.141.1\n")
            good_sha = hashlib.sha256(zip_bytes).hexdigest()

            releases_payload = [
                {
                    "tag_name": "v0.3.0-alpha",
                    "name": "Ecphory v0.3.0-alpha",
                    "prerelease": True,
                    "draft": False,
                    "published_at": "2026-12-31T10:00:00Z",
                    "html_url": "https://github.com/Minko22/Ecphory/releases/tag/v0.3.0-alpha",
                    "body": f"新增办公文档解析与自动更新。\n\n**Ecphory.zip SHA-256**\n`{good_sha}`",
                    "assets": [
                        {
                            "name": "Ecphory.zip",
                            "size": len(zip_bytes),
                            "digest": f"sha256:{good_sha}",
                            "browser_download_url": "https://github.com/Minko22/Ecphory/releases/download/v0.3.0-alpha/Ecphory.zip",
                        }
                    ],
                },
                {
                    "tag_name": "v0.2.0",
                    "name": "Ecphory v0.2.0",
                    "prerelease": False,
                    "draft": False,
                    "published_at": "2026-12-30T10:00:00Z",
                    "html_url": "https://github.com/Minko22/Ecphory/releases/tag/v0.2.0",
                    "body": "稳定版",
                    "assets": [
                        {
                            "name": "Ecphory.zip",
                            "size": len(zip_bytes),
                            "digest": f"sha256:{good_sha}",
                            "browser_download_url": "https://github.com/Minko22/Ecphory/releases/download/v0.2.0/Ecphory.zip",
                        }
                    ],
                },
            ]

            def transport_handler(request: httpx.Request) -> httpx.Response:
                if request.url.host == "api.github.com" and request.url.path == "/repos/Minko22/Ecphory/releases":
                    return httpx.Response(200, json=releases_payload)
                if request.url.host == "github.com" and request.url.path.endswith("/Ecphory.zip"):
                    return httpx.Response(200, content=zip_bytes)
                return httpx.Response(404)

            def client_factory():
                return httpx.AsyncClient(transport=httpx.MockTransport(transport_handler), follow_redirects=True)

            updater = Updater(
                install_root=root,
                db_path=db_path,
                current_version="v0.1.0-alpha",
                client_factory=client_factory,
            )

            # 1. Pre-release check sees v0.3.0-alpha; stable-only check sees v0.2.0.
            chk_pre = await updater.check_for_updates(include_prerelease=True)
            self.assertTrue(chk_pre.has_update)
            self.assertEqual(chk_pre.latest_version, "v0.3.0-alpha")
            self.assertEqual(chk_pre.expected_sha256, good_sha)

            chk_stable = await updater.check_for_updates(include_prerelease=False)
            self.assertTrue(chk_stable.has_update)
            self.assertEqual(chk_stable.latest_version, "v0.2.0")

            # 2. Tampered SHA-256 aborts cleanly without touching program files or DB.
            releases_payload[0]["assets"][0].pop("digest")
            releases_payload[0]["body"] = ""
            with mock.patch.object(updater, "_download_release_zip") as download:
                with self.assertRaisesRegex(UpdateError, "SHA-256"):
                    await updater.apply_update()
                download.assert_not_called()

            releases_payload[0]["assets"][0]["digest"] = "sha256:" + ("0" * 64)
            with self.assertRaisesRegex(UpdateError, "SHA-256"):
                await updater.apply_update(include_prerelease=True)
            self.assertEqual((root / "apps/assistant/api.py").read_text(encoding="utf-8"), "# old v0.1.0-alpha\n")

            # 3. Untrusted download host rejected.
            releases_payload[0]["assets"][0]["digest"] = f"sha256:{good_sha}"
            releases_payload[0]["assets"][0]["browser_download_url"] = "https://evil.example.com/Ecphory.zip"
            with self.assertRaisesRegex(UpdateError, "不受信任"):
                await updater.apply_update(include_prerelease=True)

            # 4. Valid upgrade succeeds, updates code, creates backup, and keeps ALL chats/memories/workspace intact!
            releases_payload[0]["assets"][0]["browser_download_url"] = (
                "https://github.com/Minko22/Ecphory/releases/download/v0.3.0-alpha/Ecphory.zip"
            )
            res = await updater.apply_update(include_prerelease=True)
            self.assertTrue(res.updated)
            self.assertTrue(res.sha256_verified)
            self.assertEqual(res.new_version, "v0.3.0-alpha")
            self.assertEqual(res.preserved_sessions, 1)
            self.assertEqual(res.preserved_memories, 1)
            self.assertTrue(Path(res.backup_path).is_file())

            # Program files updated:
            self.assertIn("v0.3.0", (root / "apps/assistant/api.py").read_text(encoding="utf-8"))
            self.assertIn('APP_VERSION = "0.3.0"', (root / "christmas_eve/version.py").read_text(encoding="utf-8"))

            # User data 100% preserved:
            reopened = Storage(db_path)
            self.assertEqual(len(reopened.list_sessions()), 1)
            self.assertEqual(reopened.list_sessions()[0].title, "我的历史对话")
            self.assertEqual(len(reopened.list_messages(sess.id)), 2)
            self.assertEqual(reopened.get_memory(mem.id).content, "我的沟通偏好是先说结论")
            self.assertEqual((root / "data/workspace/我的笔记.md").read_text(encoding="utf-8"), "# 个人笔记\n绝不能丢失的内容\n")

    def test_http_api_update_guards_auth_safe_mode_git_and_busy(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_env = {
                k: os.environ.get(k)
                for k in ("CE_DATA_DIR", "CE_WORKSPACE_DIR", "CE_SAFE_MODE", "CE_MANAGED_RESTART", "CE_DISABLE_AUTO_EXIT")
            }
            os.environ["CE_DATA_DIR"] = tmp
            os.environ["CE_WORKSPACE_DIR"] = str(Path(tmp) / "workspace")
            os.environ["CE_SAFE_MODE"] = "1"
            os.environ["CE_DISABLE_AUTO_EXIT"] = "1"
            try:
                with TestClient(app, base_url="http://127.0.0.1:8766") as client:
                    home = client.get("/")
                    headers = {"X-CE-Token": home.headers["X-CE-Token"]}

                    # Missing token blocked.
                    self.assertEqual(client.get("/api/updates/check").status_code, 403)
                    self.assertEqual(client.post("/api/updates/apply").status_code, 403)

                    # Bootstrap exposes app_version.
                    boot = client.get("/api/bootstrap", headers=headers).json()
                    self.assertTrue(boot["app_version"].startswith("v"))

                    # Safe mode blocks apply.
                    res_safe = client.post("/api/updates/apply", headers=headers, json={})
                    self.assertEqual(res_safe.status_code, 400)
                    self.assertIn("安全隔离模式", res_safe.json()["detail"])

                    # Active run blocks apply with 409.
                    import asyncio
                    app.state.harness._active_runs["run_busy_test"] = asyncio.Event()
                    try:
                        res_busy = client.post("/api/updates/apply", headers=headers, json={})
                        self.assertEqual(res_busy.status_code, 409)
                    finally:
                        app.state.harness._active_runs.pop("run_busy_test", None)
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
