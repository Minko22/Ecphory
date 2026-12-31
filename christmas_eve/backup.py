"""Whitelist-based personal data export, verified backup, and safe cross-machine migration for Ecphory."""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import sqlite3
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from christmas_eve.storage import (
    BACKUP_LOCK,
    PORTABLE_UI_PREF_KEYS,
    Storage,
    utc_now_iso,
)
from christmas_eve.version import APP_VERSION

BACKUP_FORMAT_VERSION = "2"
BACKUP_PACKAGE_TYPE = "personal_backup"

# Unified size limits shared identically by export AND restore (Issue 6).
MAX_BACKUP_ZIP_BYTES = 256 * 1024 * 1024  # 256 MB
MAX_BACKUP_UNCOMPRESSED_BYTES = 512 * 1024 * 1024  # 512 MB
MAX_RESTORE_ZIP_BYTES = MAX_BACKUP_ZIP_BYTES
MAX_RESTORE_UNCOMPRESSED_BYTES = MAX_BACKUP_UNCOMPRESSED_BYTES

WHITELIST_APP_SETTING_KEYS: frozenset[str] = frozenset({"memory_capacity", "ui_preferences"})

PRIVACY_WARNING = (
    "此个人备份包仅包含你的正常对话、摘要、长期记忆、笔记本及基础界面偏好（已排除文件改动快照、工作区路径、运行审计日志、临时会话与密钥）。"
    "但你主动写入对话、长期记忆和笔记本中的文字仍会完整保留，请妥善保管，切勿公开发布或分享给他人。"
)


class BackupError(ValueError):
    """Recoverable validation, size-limit, or I/O error during personal backup or restore."""


def _ts_slug() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def _collect_db_counts(conn: sqlite3.Connection) -> dict[str, int]:
    tables = [
        "sessions",
        "messages",
        "session_compactions",
        "memories",
        "memory_candidates",
        "notebooks",
        "notebook_sources",
        "notebook_notes",
        "file_changes",
        "audit_runs",
    ]
    counts: dict[str, int] = {}
    for tbl in tables:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (tbl,)
        ).fetchone()
        if not exists:
            counts[tbl] = 0
        else:
            counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
    return counts


def _sanitize_message_metadata_for_backup(raw_meta_json: str | None) -> str:
    """
    Strip machine-specific workspace paths, file diff snapshots, approval modes, and internal tool payloads
    from message metadata while preserving user-facing citations, notebook refs, and attachment text.
    """
    try:
        meta = json.loads(raw_meta_json or "{}")
    except ValueError:
        return "{}"
    if not isinstance(meta, dict):
        return "{}"

    clean: dict[str, Any] = {}
    for keep_key in (
        "cited_memories",
        "cited_sources",
        "notebook_id",
        "notebook_title",
        "notebook_mode",
        "memory_extraction",
    ):
        if keep_key in meta:
            clean[keep_key] = meta[keep_key]

    if isinstance(meta.get("attachments"), list):
        safe_atts = []
        for att in meta["attachments"]:
            if not isinstance(att, dict):
                continue
            safe_att = {
                k: v
                for k, v in att.items()
                if k not in ("workspace_rel_path", "image_base64")
            }
            if isinstance(safe_att.get("meta"), dict):
                safe_att["meta"] = {
                    mk: mv for mk, mv in safe_att["meta"].items() if mk != "workspace_rel_path"
                }
            safe_atts.append(safe_att)
        if safe_atts:
            clean["attachments"] = safe_atts

    if isinstance(meta.get("metrics"), dict):
        drop_metric_keys = {"workspace_dir", "approval_mode"}
        clean["metrics"] = {
            mk: mv for mk, mv in meta["metrics"].items() if mk not in drop_metric_keys
        }

    # Omit tool_events (which can carry file diff previews, change_ids, arguments, and workspace paths)
    # and run_id (since audit_runs are excluded from personal backups).
    return json.dumps(clean, ensure_ascii=False)


def _sanitize_source_meta_for_backup(raw_meta_json: str | None) -> str:
    try:
        meta = json.loads(raw_meta_json or "{}")
    except ValueError:
        return "{}"
    if not isinstance(meta, dict):
        return "{}"
    clean = {k: v for k, v in meta.items() if k != "workspace_rel_path"}
    return json.dumps(clean, ensure_ascii=False)


def _sanitize_ui_prefs_value(raw_val: str | None) -> str | None:
    if not raw_val:
        return None
    try:
        parsed = json.loads(raw_val)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    filtered = {
        k: str(v)[:40]
        for k, v in parsed.items()
        if k in PORTABLE_UI_PREF_KEYS and isinstance(v, (str, int, float, bool))
    }
    return json.dumps(filtered, ensure_ascii=False)


def _sanitize_restored_db_in_place(db_path: Path) -> None:
    """
    Apply security & privacy filtering when importing ANY backup (including legacy v1/v0.1.0 backups):
    - Never re-bind old machine workspace_dir on sessions.
    - Never import executable file_changes undo snapshots or internal audit_runs logs.
    - Keep only whitelisted safe app_settings keys.
    - Sanitize workspace_dir / workspace_rel_path from nested JSON metadata.
    """
    conn = sqlite3.connect(db_path, timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            conn.execute("PRAGMA foreign_keys = OFF;")
            # 1. Remove non-normal sessions if any and clear old machine workspace paths
            conn.execute("DELETE FROM sessions WHERE mode != 'normal'")
            conn.execute("UPDATE sessions SET workspace_dir = NULL")

            # 2. Clear executable file change undo records and internal audit logs
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='file_changes'").fetchone():
                conn.execute("DELETE FROM file_changes")
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='audit_runs'").fetchone():
                conn.execute("DELETE FROM audit_runs")

            # 3. Clean message metadata JSON
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='messages'").fetchone():
                rows = conn.execute("SELECT id, metadata_json FROM messages").fetchall()
                for r in rows:
                    cleaned = _sanitize_message_metadata_for_backup(r["metadata_json"])
                    if cleaned != (r["metadata_json"] or "{}"):
                        conn.execute("UPDATE messages SET metadata_json = ? WHERE id = ?", (cleaned, r["id"]))

            # 4. Clean notebook_sources meta_json
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='notebook_sources'").fetchone():
                rows = conn.execute("SELECT id, meta_json FROM notebook_sources").fetchall()
                for r in rows:
                    cleaned = _sanitize_source_meta_for_backup(r["meta_json"])
                    if cleaned != (r["meta_json"] or "{}"):
                        conn.execute("UPDATE notebook_sources SET meta_json = ? WHERE id = ?", (cleaned, r["id"]))

            # 5. Filter app_settings to portable whitelist only
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='app_settings'").fetchone():
                srows = conn.execute("SELECT key, value FROM app_settings").fetchall()
                for r in srows:
                    if r["key"] not in WHITELIST_APP_SETTING_KEYS:
                        conn.execute("DELETE FROM app_settings WHERE key = ?", (r["key"],))
                    elif r["key"] == "ui_preferences":
                        safe_v = _sanitize_ui_prefs_value(r["value"])
                        if safe_v is None:
                            conn.execute("DELETE FROM app_settings WHERE key = ?", (r["key"],))
                        else:
                            conn.execute("UPDATE app_settings SET value = ? WHERE key = ?", (safe_v, r["key"]))

            # 6. Drop any orphan messages/compactions/candidates AND non-active compactions (prevent deleted-message summary leaks!)
            conn.execute("DELETE FROM messages WHERE session_id NOT IN (SELECT id FROM sessions)")
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_compactions'").fetchone():
                conn.execute(
                    "DELETE FROM session_compactions WHERE status != 'active' "
                    "OR session_id NOT IN (SELECT id FROM sessions)"
                )
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_candidates'").fetchone():
                conn.execute(
                    "DELETE FROM memory_candidates WHERE source_session_id IS NOT NULL "
                    "AND source_session_id NOT IN (SELECT id FROM sessions)"
                )
        conn.execute("VACUUM;")
    finally:
        conn.close()


def _build_whitelisted_backup_db(src_snap_path: Path, out_db_path: Path) -> tuple[dict[str, int], dict[str, str]]:
    """
    Construct a brand-new, clean portable SQLite database using an explicit data whitelist.
    Never modifies the user's live database.
    """
    # Initialize clean target schema via Storage (ensures exact up-to-date tables & indexes)
    Storage(out_db_path)

    src = sqlite3.connect(src_snap_path, timeout=15.0)
    src.row_factory = sqlite3.Row
    dst = sqlite3.connect(out_db_path, timeout=15.0)
    dst.row_factory = sqlite3.Row
    portable_prefs: dict[str, str] = {}
    try:
        src_tables = {
            r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        with dst:
            dst.execute("PRAGMA foreign_keys = OFF;")

            # 1. Notebooks
            if "notebooks" in src_tables:
                for r in src.execute("SELECT * FROM notebooks ORDER BY rowid ASC"):
                    dst.execute(
                        "INSERT INTO notebooks (id, title, description, instructions, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (r["id"], r["title"], r["description"], r["instructions"], r["created_at"], r["updated_at"]),
                    )

            # 2. Notebook Sources (preserve user content intact; strip workspace_rel_path from meta)
            if "notebook_sources" in src_tables:
                for r in src.execute("SELECT * FROM notebook_sources ORDER BY rowid ASC"):
                    dst.execute(
                        """
                        INSERT INTO notebook_sources (
                            id, notebook_id, title, kind, ext, summary, content,
                            char_count, enabled, warnings_json, meta_json, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            r["id"], r["notebook_id"], r["title"], r["kind"], r["ext"],
                            r["summary"], r["content"], r["char_count"], r["enabled"],
                            r["warnings_json"], _sanitize_source_meta_for_backup(r["meta_json"]),
                            r["created_at"], r["updated_at"],
                        ),
                    )

            # 3. Notebook Notes
            if "notebook_notes" in src_tables:
                for r in src.execute("SELECT * FROM notebook_notes ORDER BY rowid ASC"):
                    dst.execute(
                        """
                        INSERT INTO notebook_notes (
                            id, notebook_id, title, content, kind, pinned, source_message_id, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            r["id"], r["notebook_id"], r["title"], r["content"], r["kind"],
                            r["pinned"], r["source_message_id"], r["created_at"], r["updated_at"],
                        ),
                    )

            # 4. Normal Sessions ONLY (clear workspace_dir so old machine paths NEVER leak!)
            included_session_ids: set[str] = set()
            if "sessions" in src_tables:
                for r in src.execute("SELECT * FROM sessions WHERE mode = 'normal' ORDER BY rowid ASC"):
                    d = dict(r)
                    included_session_ids.add(d["id"])
                    dst.execute(
                        """
                        INSERT INTO sessions (
                            id, title, title_is_auto, mode, trust_zone, model, workspace_dir, notebook_id, created_at, updated_at
                        ) VALUES (?, ?, ?, 'normal', ?, ?, NULL, ?, ?, ?)
                        """,
                        (
                            d["id"], d["title"], d.get("title_is_auto", 0), d["trust_zone"], d.get("model"),
                            d.get("notebook_id"), d["created_at"], d["updated_at"],
                        ),
                    )

            # 5. Messages (preserve original user & AI content 100%; sanitize metadata JSON)
            if "messages" in src_tables:
                for r in src.execute("SELECT * FROM messages ORDER BY rowid ASC"):
                    if r["session_id"] not in included_session_ids:
                        continue
                    dst.execute(
                        """
                        INSERT INTO messages (
                            id, session_id, role, content, thinking, status,
                            model, execution_location, metadata_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            r["id"], r["session_id"], r["role"], r["content"], r["thinking"],
                            r["status"], r["model"], r["execution_location"],
                            _sanitize_message_metadata_for_backup(r["metadata_json"]),
                            r["created_at"],
                        ),
                    )

            # 6. Session Compactions — export ONLY active summaries (NEVER export invalidated/superseded/reverted residuals!)
            if "session_compactions" in src_tables:
                for r in src.execute(
                    "SELECT * FROM session_compactions WHERE status = 'active' ORDER BY rowid ASC"
                ):
                    if r["session_id"] not in included_session_ids:
                        continue
                    dst.execute(
                        """
                        INSERT INTO session_compactions (
                            id, session_id, version, status, trigger_mode, summary_text, structured_json,
                            start_message_id, end_message_id, covered_message_ids_json, covered_count,
                            parent_compaction_ids_json, model, original_tokens_est, summary_tokens_est,
                            saved_tokens_est, duration_ms, invalidated_reason, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            r["id"], r["session_id"], r["version"], r["status"], r["trigger_mode"],
                            r["summary_text"], r["structured_json"], r["start_message_id"],
                            r["end_message_id"], r["covered_message_ids_json"], r["covered_count"],
                            r["parent_compaction_ids_json"], r["model"], r["original_tokens_est"],
                            r["summary_tokens_est"], r["saved_tokens_est"], r["duration_ms"],
                            r["invalidated_reason"], r["created_at"], r["updated_at"],
                        ),
                    )

            # 7. Long-Term Memories
            if "memories" in src_tables:
                for r in src.execute("SELECT * FROM memories ORDER BY rowid ASC"):
                    d = dict(r)
                    dst.execute(
                        """
                        INSERT INTO memories (
                            id, content, category, scope, enabled,
                            source_session_id, source_message_id, source_note,
                            version, confidence, origin, protected, use_count, last_used_at,
                            previous_content, previous_scope, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            d["id"], d["content"], d.get("category", "preference"),
                            d.get("scope", "global"), d.get("enabled", 1),
                            d.get("source_session_id"), d.get("source_message_id"),
                            d.get("source_note", ""), d.get("version", 1),
                            d.get("confidence", 1.0), d.get("origin", "manual"),
                            d.get("protected", 1 if d.get("origin", "manual") == "manual" else 0),
                            d.get("use_count", 0), d.get("last_used_at"),
                            d.get("previous_content"), d.get("previous_scope"),
                            d["created_at"], d["updated_at"],
                        ),
                    )

            # 8. Pending Memory Candidates (only for normal sessions or detached)
            if "memory_candidates" in src_tables:
                for r in src.execute("SELECT * FROM memory_candidates ORDER BY rowid ASC"):
                    sid = r["source_session_id"]
                    if sid is not None and sid not in included_session_ids:
                        continue
                    dst.execute(
                        """
                        INSERT INTO memory_candidates (
                            id, op, target_memory_id, content, category, scope,
                            reason, confidence, source_session_id, source_message_id, status, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            r["id"], r["op"], r["target_memory_id"], r["content"], r["category"],
                            r["scope"], r["reason"], r["confidence"], r["source_session_id"],
                            r["source_message_id"], r["status"], r["created_at"],
                        ),
                    )

            # 9. Whitelisted Portable App Settings ONLY (memory_capacity + ui_preferences)
            if "app_settings" in src_tables:
                for r in src.execute("SELECT key, value, updated_at FROM app_settings"):
                    key = r["key"]
                    if key not in WHITELIST_APP_SETTING_KEYS:
                        continue
                    val = r["value"]
                    if key == "ui_preferences":
                        val = _sanitize_ui_prefs_value(val)
                        if val is None:
                            continue
                        portable_prefs = json.loads(val)
                    dst.execute(
                        "INSERT INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)",
                        (key, val, r["updated_at"]),
                    )

            # Explicitly excluded: file_changes (0 rows) and audit_runs (0 rows)!
            dst.execute("PRAGMA foreign_keys = ON;")

        dst.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        dst.execute("VACUUM;")
        chk = dst.execute("PRAGMA quick_check;").fetchone()
        if not chk or str(chk[0]).lower() != "ok":
            raise BackupError("白名单备份库一致性校验未通过。")
        counts = _collect_db_counts(dst)
        return counts, portable_prefs
    finally:
        dst.close()
        src.close()


def export_session_payload(storage: Storage, session_id: str) -> dict[str, Any]:
    sess = storage.get_session(session_id)
    if not sess:
        raise LookupError("找不到指定的对话")
    msgs = storage.list_messages(session_id)
    comps = storage.list_compactions(session_id, only_active=True)
    sess_dict = sess.model_dump()
    sess_dict["workspace_dir"] = None
    safe_msgs = []
    for m in msgs:
        md = m.model_dump()
        md["metadata"] = json.loads(_sanitize_message_metadata_for_backup(json.dumps(md.get("metadata") or {}, ensure_ascii=False)))
        safe_msgs.append(md)
    return {
        "format_version": BACKUP_FORMAT_VERSION,
        "export_type": "single_session",
        "app_version": APP_VERSION,
        "exported_at": utc_now_iso(),
        "privacy_warning": PRIVACY_WARNING,
        "session": sess_dict,
        "messages": safe_msgs,
        "compactions": [c.model_dump() for c in comps],
    }


def export_all_sessions_payload(storage: Storage) -> dict[str, Any]:
    sessions = storage.list_sessions(limit=50_000)
    items = []
    for s in sessions:
        sd = s.model_dump()
        sd["workspace_dir"] = None
        safe_msgs = []
        for m in storage.list_messages(s.id):
            md = m.model_dump()
            md["metadata"] = json.loads(_sanitize_message_metadata_for_backup(json.dumps(md.get("metadata") or {}, ensure_ascii=False)))
            safe_msgs.append(md)
        items.append(
            {
                "session": sd,
                "messages": safe_msgs,
                "compactions": [c.model_dump() for c in storage.list_compactions(s.id, only_active=True)],
            }
        )
    return {
        "format_version": BACKUP_FORMAT_VERSION,
        "export_type": "all_sessions",
        "app_version": APP_VERSION,
        "exported_at": utc_now_iso(),
        "privacy_warning": PRIVACY_WARNING,
        "session_count": len(items),
        "sessions": items,
    }


def export_memories_payload(storage: Storage) -> dict[str, Any]:
    memories = storage.list_memories(only_enabled=False)
    return {
        "format_version": BACKUP_FORMAT_VERSION,
        "export_type": "memories",
        "app_version": APP_VERSION,
        "exported_at": utc_now_iso(),
        "privacy_warning": PRIVACY_WARNING,
        "memory_count": len(memories),
        "memory_capacity": storage.get_memory_capacity(),
        "memories": [m.model_dump() for m in memories],
    }


def export_notebooks_payload(storage: Storage, notebook_id: str | None = None) -> dict[str, Any]:
    if notebook_id:
        nb = storage.get_notebook(notebook_id)
        if not nb:
            raise LookupError("找不到指定的笔记本")
        nbs = [nb]
    else:
        nbs = storage.list_notebooks(limit=5000)
    items = []
    for nb in nbs:
        safe_sources = []
        for s in storage.list_notebook_sources(nb.id):
            sd = s.model_dump()
            if isinstance(sd.get("meta"), dict):
                sd["meta"] = {k: v for k, v in sd["meta"].items() if k != "workspace_rel_path"}
            safe_sources.append(sd)
        items.append(
            {
                "notebook": nb.model_dump(),
                "sources": safe_sources,
                "notes": [nt.model_dump() for nt in storage.list_notebook_notes(nb.id)],
            }
        )
    return {
        "format_version": BACKUP_FORMAT_VERSION,
        "export_type": "notebook" if notebook_id else "all_notebooks",
        "app_version": APP_VERSION,
        "exported_at": utc_now_iso(),
        "privacy_warning": PRIVACY_WARNING,
        "notebook_count": len(items),
        "notebooks": items,
    }


def create_personal_backup_zip(
    storage: Storage,
    *,
    max_zip_bytes: int = MAX_BACKUP_ZIP_BYTES,
    max_uncompressed_bytes: int = MAX_BACKUP_UNCOMPRESSED_BYTES,
) -> tuple[str, bytes, dict[str, Any]]:
    """
    Create a clean, whitelist-only, SHA-256 verified personal backup ZIP:
    1. Snapshots live SQLite via Online Backup API into a temp copy (never modifies live DB).
    2. Rebuilds a clean portable DB with ONLY whitelisted personal data (zero file_changes, zero audit_runs,
       zero local workspace absolute paths, zero approval/auto-exec state, zero secrets).
    3. Checks unified size limits BEFORE and AFTER compression without ever silently dropping user data.
    4. Runs full inspect_personal_backup_zip() self-verification so an unrestorable backup is NEVER delivered!
    """
    with BACKUP_LOCK:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            raw_snap = td_path / "raw_snapshot.db"
            clean_db = td_path / "assistant.db"

            src = sqlite3.connect(storage.db_path, timeout=15.0)
            dst = sqlite3.connect(raw_snap, timeout=15.0)
            try:
                src.execute("PRAGMA wal_checkpoint(PASSIVE);")
                src.backup(dst)
                dst.commit()
                chk = dst.execute("PRAGMA quick_check;").fetchone()
                if not chk or str(chk[0]).lower() != "ok":
                    raise BackupError("数据库一致性校验未通过，无法生成个人备份包。")
            finally:
                dst.close()
                src.close()

            counts, portable_prefs = _build_whitelisted_backup_db(raw_snap, clean_db)
            db_bytes = clean_db.read_bytes()

    if len(db_bytes) > max_uncompressed_bytes:
        mb_actual = round(len(db_bytes) / (1024 * 1024), 1)
        mb_limit = round(max_uncompressed_bytes / (1024 * 1024), 1)
        raise BackupError(
            f"当前可迁移个人数据解压体积为 {mb_actual} MB，超过了单备份包安全恢复上限（{mb_limit} MB）。"
            "系统绝不会静默删减你的聊天、记忆或笔记；请先清理不再需要的大型笔记本资料，或改用分项导出（对话 / 记忆 / 笔记本）。"
        )

    db_sha256 = hashlib.sha256(db_bytes).hexdigest()
    created_at = utc_now_iso()
    manifest = {
        "format_version": BACKUP_FORMAT_VERSION,
        "package_type": BACKUP_PACKAGE_TYPE,
        "app_version": APP_VERSION,
        "created_at": created_at,
        "contains_private_data": True,
        "privacy_warning": PRIVACY_WARNING,
        "db_filename": "assistant.db",
        "db_size_bytes": len(db_bytes),
        "db_sha256": db_sha256,
        "counts": counts,
        "portable_preferences": portable_prefs,
        "includes": [
            "normal_sessions",
            "messages",
            "session_compactions",
            "memories",
            "memory_candidates",
            "notebooks",
            "notebook_sources",
            "notebook_notes",
            "portable_ui_preferences",
            "memory_capacity",
        ],
        "excludes": [
            "file_changes_and_binary_undo_snapshots",
            "audit_runs_and_internal_logs",
            "workspace_absolute_paths",
            "external_workspaces",
            "ephemeral_sessions",
            "temporary_attachments_cache",
            "model_weights",
            "tool_approvals_and_auto_exec_permissions",
            "env_files_and_api_keys",
            "venv_and_dev_environment",
        ],
    }

    readme_txt = (
        "Ecphory 个人数据备份包（私人数据，请勿公开发布）\n"
        "========================================\n"
        f"创建时间（UTC）：{created_at}\n"
        f"Ecphory 版本：{APP_VERSION}\n"
        f"数据格式版本：{BACKUP_FORMAT_VERSION}（白名单精简迁移格式）\n"
        f"数据库 SHA-256：{db_sha256}\n\n"
        "包含内容：\n"
        f"- 正常对话：{counts['sessions']} 段（原始消息 {counts['messages']} 条，无损摘要 {counts['session_compactions']} 条）\n"
        f"- 长期记忆：{counts['memories']} 条（待确认建议 {counts['memory_candidates']} 条）\n"
        f"- 笔记本：{counts['notebooks']} 个（资料 {counts['notebook_sources']} 份，笔记 {counts['notebook_notes']} 条）\n"
        "- 基础个人界面偏好与长期记忆容量设置\n\n"
        "已自动排除（不迁移）：\n"
        "- 文件改动前后快照与二进制撤销副本（file_changes）\n"
        "- 内部运行审计日志（audit_runs）\n"
        "- 原电脑工作区绝对路径、外部工作区文件、旧工具高权限授权状态\n"
        "- 临时会话、临时附件缓存、模型权重、密钥与环境变量\n\n"
        "隐私提示：\n"
        "- 你主动写入聊天、长期记忆与笔记本中的正文会完整保留，如其中包含个人敏感信息，请妥善保管本文件。\n\n"
        "换机迁移 / 恢复方法：\n"
        "在新电脑或当前 Ecphory 中打开「设置 → 数据管理 → 从备份恢复」，选择本 ZIP 文件并确认即可。\n"
        "恢复后请重新选择工作区，工具权限默认重置为安全确认模式。\n"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
        zf.writestr("assistant.db", db_bytes)
        zf.writestr("README_PERSONAL_BACKUP.txt", readme_txt.encode("utf-8"))

    zip_bytes = buf.getvalue()
    if len(zip_bytes) > max_zip_bytes:
        mb_z = round(len(zip_bytes) / (1024 * 1024), 1)
        mb_l = round(max_zip_bytes / (1024 * 1024), 1)
        raise BackupError(
            f"生成的个人备份压缩包体积为 {mb_z} MB，超过恢复上限（{mb_l} MB），已中止导出以防交付无法恢复的备份包。"
            "请先分项导出对话/记忆/笔记本或清理体积较大的笔记本资料后再备份。"
        )

    # Mandatory post-export restorability self-check (Issue 6): NEVER deliver an unrestorable backup!
    inspect_personal_backup_zip(
        zip_bytes,
        max_zip_bytes=max_zip_bytes,
        max_uncompressed_bytes=max_uncompressed_bytes,
    )

    filename = f"ecphory-personal-backup-{_ts_slug()}.zip"
    return filename, zip_bytes, manifest


def inspect_personal_backup_zip(
    zip_bytes: bytes,
    *,
    max_zip_bytes: int = MAX_BACKUP_ZIP_BYTES,
    max_uncompressed_bytes: int = MAX_BACKUP_UNCOMPRESSED_BYTES,
) -> dict[str, Any]:
    """
    Strictly validate a personal backup ZIP in memory + temp SQLite file WITHOUT touching live data.
    Returns manifest, verified counts, and integrity status.
    """
    if not zip_bytes:
        raise BackupError("上传的备份文件为空。")
    if len(zip_bytes) > max_zip_bytes:
        raise BackupError(f"备份包过大（>{max_zip_bytes // (1024 * 1024)} MB），已拒绝读取。")

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
    except zipfile.BadZipFile as exc:
        raise BackupError("不是有效的 ZIP 备份包，请检查文件是否损坏。") from exc

    with zf:
        total_uncomp = 0
        names: set[str] = set()
        for info in zf.infolist():
            norm = info.filename.replace("\\", "/")
            if norm.startswith("/") or ".." in Path(norm).parts:
                raise BackupError("备份包包含不安全路径，已拒绝导入。")
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise BackupError("备份包包含符号链接，已拒绝导入。")
            total_uncomp += max(0, info.file_size)
            if total_uncomp > max_uncompressed_bytes:
                raise BackupError("备份包解压体积超出安全上限，已拒绝导入。")
            names.add(norm)

        if "manifest.json" not in names or "assistant.db" not in names:
            raise BackupError("该文件不是有效的 Ecphory 个人备份包（缺少 manifest.json 或 assistant.db）。")

        with zf.open("manifest.json", "r") as mfp:
            raw_manifest = mfp.read(1024 * 1024 + 1)
        if len(raw_manifest) > 1024 * 1024:
            raise BackupError("备份清单 manifest.json 体积异常，已拒绝导入。")
        try:
            manifest = json.loads(raw_manifest.decode("utf-8"))
        except Exception as exc:
            raise BackupError(f"备份清单 manifest.json 解析失败：{exc}") from exc

        if not isinstance(manifest, dict) or manifest.get("package_type") != BACKUP_PACKAGE_TYPE:
            raise BackupError("该压缩包不是 Ecphory 个人备份包（注意：不能将程序发布包当作个人数据恢复）。")

        expected_sha = str(manifest.get("db_sha256") or "").strip().lower()
        with zf.open("assistant.db", "r") as dfp:
            db_bytes = dfp.read(max_uncompressed_bytes + 1)
        if len(db_bytes) > max_uncompressed_bytes:
            raise BackupError("备份数据库解压体积超出安全上限，已拒绝导入。")
        if not db_bytes.startswith(b"SQLite format 3\x00"):
            raise BackupError("备份包内的 assistant.db 不是有效的 SQLite 数据库文件。")

        actual_sha = hashlib.sha256(db_bytes).hexdigest().lower()
        if not expected_sha or not hmac.compare_digest(actual_sha, expected_sha):
            raise BackupError("备份包完整性校验（SHA-256）未通过，文件可能已损坏或被篡改。")

    # Validate SQLite integrity, schema, and reject unexpected SQLite triggers/views.
    with tempfile.TemporaryDirectory() as td:
        tmp_db = Path(td) / "verify.db"
        tmp_db.write_bytes(db_bytes)
        conn = sqlite3.connect(tmp_db, timeout=10.0)
        try:
            chk = conn.execute("PRAGMA quick_check;").fetchone()
            if not chk or str(chk[0]).lower() != "ok":
                raise BackupError("备份包内数据库完整性检查（quick_check）未通过，已拒绝恢复。")
            triggers = conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('trigger', 'view')"
            ).fetchall()
            if triggers:
                raise BackupError("备份数据库包含未受支持的触发器或视图对象，已拒绝导入以防安全风险。")
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            required = {"sessions", "messages", "memories"}
            missing = sorted(required - tables)
            if missing:
                raise BackupError(f"备份数据库缺少必要数据表：{', '.join(missing)}。")
            actual_counts = _collect_db_counts(conn)
        finally:
            conn.close()

    return {
        "valid": True,
        "sha256_verified": True,
        "manifest": manifest,
        "counts": actual_counts,
        "db_bytes": db_bytes,
    }


def restore_personal_backup_zip(
    storage: Storage,
    zip_bytes: bytes,
    *,
    confirmed: bool = False,
) -> dict[str, Any]:
    """
    Safely restore or migrate personal data from a verified Ecphory backup ZIP:
    - Validates manifest, SHA-256, SQLite quick_check, and absence of triggers/views.
    - When confirmed=False, returns preview without modifying anything.
    - When confirmed=True:
      1. Auto-backs up current live DB into data/backups/assistant-pre-restore-*.db.
      2. Migrates & sanitizes the incoming DB in an isolated temp copy (stripping legacy file_changes,
         audit_runs, old machine workspace_dir, and non-whitelisted settings!).
      3. Restores cleanly via SQLite Online Backup API and auto-rolls back on any error.
    """
    inspected = inspect_personal_backup_zip(zip_bytes)
    db_bytes: bytes = inspected["db_bytes"]
    manifest: dict[str, Any] = inspected["manifest"]

    if not confirmed:
        return {
            "restored": False,
            "requires_confirmation": True,
            "sha256_verified": True,
            "manifest": manifest,
            "counts": inspected["counts"],
            "message": (
                "备份校验通过。确认恢复将覆盖当前对话、长期记忆与笔记本（恢复前会自动备份当前数据；"
                "恢复后工作区将重置为本机默认目录，工具权限恢复为安全确认模式，不导入旧电脑文件撤销记录）。"
            ),
        }

    with BACKUP_LOCK:
        # 1. Auto-backup current live database before overwriting!
        backup_dir = storage.db_path.parent / "backups"
        if backup_dir.exists() and (backup_dir.is_symlink() or backup_dir.is_junction()):
            raise BackupError("备份目录已重定向，已拒绝恢复以保护本机数据。")
        backup_dir.mkdir(parents=True, exist_ok=True)
        pre_restore_backup = backup_dir / f"assistant-pre-restore-{_ts_slug()}-{uuid.uuid4().hex[:4]}.db"
        had_live_db = storage.db_path.exists()
        if had_live_db:
            src_live = sqlite3.connect(storage.db_path, timeout=15.0)
            dst_bak = sqlite3.connect(pre_restore_backup, timeout=15.0)
            try:
                src_live.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                src_live.backup(dst_bak)
                dst_bak.commit()
                chk = dst_bak.execute("PRAGMA quick_check;").fetchone()
                if not chk or str(chk[0]).lower() != "ok":
                    raise BackupError("恢复前自动备份当前数据库失败，已中止恢复。")
            finally:
                dst_bak.close()
                src_live.close()

        # 2. Migrate & sanitize incoming DB in isolated temp file BEFORE touching live DB!
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "incoming.db"
            src_path.write_bytes(db_bytes)
            try:
                # Apply additive schema migration (so legacy v0.1.0 / v1 backups get all v0.2.0 tables)
                Storage(src_path)
                # Strip legacy workspace paths, file_changes, audit_runs & unsafe settings
                _sanitize_restored_db_in_place(src_path)

                src_in = sqlite3.connect(src_path, timeout=15.0)
                dst_live = sqlite3.connect(storage.db_path, timeout=15.0)
                try:
                    src_in.backup(dst_live)
                    dst_live.commit()
                    chk = dst_live.execute("PRAGMA quick_check;").fetchone()
                    if not chk or str(chk[0]).lower() != "ok":
                        raise BackupError("恢复后数据库校验失败")
                finally:
                    dst_live.close()
                    src_in.close()

                storage._init_db()
                with storage._tx() as conn:
                    final_counts = _collect_db_counts(conn)
                ui_prefs = storage.get_ui_preferences()

                # Prune oldest pre-restore backups beyond 5 files.
                old_restores = sorted(
                    backup_dir.glob("assistant-pre-restore-*.db"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                for old_file in old_restores[5:]:
                    try:
                        old_file.unlink()
                    except OSError:
                        pass
            except Exception as exc:
                # Roll back live DB from pre-restore backup so user's original data is never corrupted!
                if had_live_db and pre_restore_backup.exists():
                    rb_src = sqlite3.connect(pre_restore_backup, timeout=15.0)
                    rb_dst = sqlite3.connect(storage.db_path, timeout=15.0)
                    try:
                        rb_src.backup(rb_dst)
                        rb_dst.commit()
                    finally:
                        rb_dst.close()
                        rb_src.close()
                raise BackupError(f"恢复失败，已自动回滚到恢复前的数据状态：{exc}") from exc

    return {
        "restored": True,
        "sha256_verified": True,
        "pre_restore_backup": str(pre_restore_backup),
        "manifest": manifest,
        "counts": final_counts,
        "ui_preferences": ui_prefs,
        "message": (
            f"已成功从备份恢复（共 {final_counts['sessions']} 段对话、{final_counts['messages']} 条消息、"
            f"{final_counts['memories']} 条记忆、{final_counts['notebooks']} 个笔记本），"
            f"原数据已自动留底备份至 {pre_restore_backup.name}；工作区与工具权限已重置为本机安全默认值。"
        ),
    }
