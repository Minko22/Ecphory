from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from pydantic import BaseModel, Field

MemoryCategory = Literal["profile", "preference", "fact", "project"]
MemoryOrigin = Literal["manual", "auto", "chat_tool"]
CandidateOp = Literal["add", "update", "forget"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SessionRecord(BaseModel):
    id: str
    title: str
    mode: Literal["normal", "ephemeral"] = "normal"
    trust_zone: Literal["local", "mock"] = "local"
    model: str | None = None
    workspace_dir: str | None = None
    created_at: str
    updated_at: str


class MessageRecord(BaseModel):
    id: str
    session_id: str
    role: Literal["user", "assistant"]
    content: str
    thinking: str = ""
    status: Literal["completed", "cancelled", "error"] = "completed"
    model: str | None = None
    execution_location: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class MemoryRecord(BaseModel):
    id: str
    content: str
    category: MemoryCategory = "preference"
    scope: str = "global"
    enabled: bool = True
    source_session_id: str | None = None
    source_message_id: str | None = None
    source_note: str = ""
    version: int = 1
    confidence: float = 1.0
    origin: MemoryOrigin = "manual"
    use_count: int = 0
    last_used_at: str | None = None
    previous_content: str | None = None
    previous_scope: str | None = None
    created_at: str
    updated_at: str


class MemoryCandidateRecord(BaseModel):
    id: str
    op: CandidateOp = "add"
    target_memory_id: str | None = None
    content: str
    category: MemoryCategory = "preference"
    scope: str = "global"
    reason: str = ""
    confidence: float = 0.8
    source_session_id: str | None = None
    source_message_id: str | None = None
    status: Literal["pending", "accepted", "dismissed"] = "pending"
    created_at: str


class FileChangeRecord(BaseModel):
    id: str
    session_id: str
    run_id: str
    workspace_dir: str
    rel_path: str
    action: Literal["create", "edit", "delete"]
    existed_before: bool
    before_content: str | None = None
    after_content: str | None = None
    diff_preview: str = ""
    reverted: bool = False
    created_at: str


class RunAuditRecord(BaseModel):
    id: str
    session_id: str
    status: Literal["completed", "cancelled", "timeout", "error"]
    model: str
    execution_location: str
    trust_zone: Literal["local", "mock"]
    num_ctx: int
    think_enabled: bool
    estimated_input_tokens: int
    trimmed_messages: int = 0
    cited_memory_ids: list[str] = Field(default_factory=list)
    excluded_memory_count: int = 0
    tool_events: list[dict[str, Any]] = Field(default_factory=list)
    prompt_snapshot: list[dict[str, Any]] = Field(default_factory=list)
    ttft_ms: int | None = None
    visible_ttft_ms: int | None = None
    load_ms: int | None = None
    total_ms: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    error_message: str | None = None
    created_at: str


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'normal',
    trust_zone TEXT NOT NULL DEFAULT 'local',
    model TEXT,
    workspace_dir TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    thinking TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'completed',
    model TEXT,
    execution_location TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session_created
    ON messages(session_id, created_at);

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'preference',
    scope TEXT NOT NULL DEFAULT 'global',
    enabled INTEGER NOT NULL DEFAULT 1,
    source_session_id TEXT,
    source_message_id TEXT,
    source_note TEXT NOT NULL DEFAULT '',
    version INTEGER NOT NULL DEFAULT 1,
    confidence REAL NOT NULL DEFAULT 1.0,
    origin TEXT NOT NULL DEFAULT 'manual',
    use_count INTEGER NOT NULL DEFAULT 0,
    last_used_at TEXT,
    previous_content TEXT,
    previous_scope TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_candidates (
    id TEXT PRIMARY KEY,
    op TEXT NOT NULL DEFAULT 'add',
    target_memory_id TEXT,
    content TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'preference',
    scope TEXT NOT NULL DEFAULT 'global',
    reason TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0.8,
    source_session_id TEXT,
    source_message_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_candidates_status
    ON memory_candidates(status, created_at DESC);

CREATE TABLE IF NOT EXISTS file_changes (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    workspace_dir TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    action TEXT NOT NULL,
    existed_before INTEGER NOT NULL,
    before_content TEXT,
    after_content TEXT,
    diff_preview TEXT NOT NULL DEFAULT '',
    reverted INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_file_changes_created
    ON file_changes(created_at DESC);

CREATE TABLE IF NOT EXISTS audit_runs (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    status TEXT NOT NULL,
    model TEXT NOT NULL,
    execution_location TEXT NOT NULL,
    trust_zone TEXT NOT NULL,
    num_ctx INTEGER NOT NULL,
    think_enabled INTEGER NOT NULL,
    estimated_input_tokens INTEGER NOT NULL,
    trimmed_messages INTEGER NOT NULL DEFAULT 0,
    cited_memory_ids_json TEXT NOT NULL DEFAULT '[]',
    excluded_memory_count INTEGER NOT NULL DEFAULT 0,
    tool_events_json TEXT NOT NULL DEFAULT '[]',
    prompt_snapshot_json TEXT NOT NULL DEFAULT '[]',
    ttft_ms INTEGER,
    visible_ttft_ms INTEGER,
    load_ms INTEGER,
    total_ms INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    error_message TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_runs_session_created
    ON audit_runs(session_id, created_at DESC);
"""


class Storage:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._tx() as conn:
            conn.executescript(SCHEMA_SQL)
            # Non-destructive additive migrations for existing user databases.
            sess_cols = {row["name"] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()}
            if "workspace_dir" not in sess_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN workspace_dir TEXT")

            mem_cols = {row["name"] for row in conn.execute("PRAGMA table_info(memories)").fetchall()}
            mem_migrations = [
                ("confidence", "REAL NOT NULL DEFAULT 1.0"),
                ("origin", "TEXT NOT NULL DEFAULT 'manual'"),
                ("use_count", "INTEGER NOT NULL DEFAULT 0"),
                ("last_used_at", "TEXT"),
                ("previous_content", "TEXT"),
                ("previous_scope", "TEXT"),
            ]
            for col_name, col_def in mem_migrations:
                if col_name not in mem_cols:
                    conn.execute(f"ALTER TABLE memories ADD COLUMN {col_name} {col_def}")

    def _row_to_session(self, row: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            id=row["id"],
            title=row["title"],
            mode=row["mode"],
            trust_zone=row["trust_zone"],
            model=row["model"],
            workspace_dir=row["workspace_dir"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_message(self, row: sqlite3.Row) -> MessageRecord:
        return MessageRecord(
            id=row["id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            thinking=row["thinking"],
            status=row["status"],
            model=row["model"],
            execution_location=row["execution_location"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
        )

    def _row_to_memory(self, row: sqlite3.Row) -> MemoryRecord:
        cat = row["category"]
        if cat not in ("profile", "preference", "fact", "project"):
            cat = "preference"
        origin = row["origin"] if row["origin"] in ("manual", "auto", "chat_tool") else "manual"
        return MemoryRecord(
            id=row["id"],
            content=row["content"],
            category=cat,
            scope=row["scope"],
            enabled=bool(row["enabled"]),
            source_session_id=row["source_session_id"],
            source_message_id=row["source_message_id"],
            source_note=row["source_note"],
            version=row["version"],
            confidence=float(row["confidence"] if row["confidence"] is not None else 1.0),
            origin=origin,
            use_count=int(row["use_count"] or 0),
            last_used_at=row["last_used_at"],
            previous_content=row["previous_content"],
            previous_scope=row["previous_scope"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_candidate(self, row: sqlite3.Row) -> MemoryCandidateRecord:
        cat = row["category"]
        if cat not in ("profile", "preference", "fact", "project"):
            cat = "preference"
        op = row["op"] if row["op"] in ("add", "update", "forget") else "add"
        return MemoryCandidateRecord(
            id=row["id"],
            op=op,
            target_memory_id=row["target_memory_id"],
            content=row["content"],
            category=cat,
            scope=row["scope"],
            reason=row["reason"],
            confidence=float(row["confidence"] if row["confidence"] is not None else 0.8),
            source_session_id=row["source_session_id"],
            source_message_id=row["source_message_id"],
            status=row["status"],
            created_at=row["created_at"],
        )

    def _row_to_file_change(self, row: sqlite3.Row) -> FileChangeRecord:
        return FileChangeRecord(
            id=row["id"],
            session_id=row["session_id"],
            run_id=row["run_id"],
            workspace_dir=row["workspace_dir"],
            rel_path=row["rel_path"],
            action=row["action"],
            existed_before=bool(row["existed_before"]),
            before_content=row["before_content"],
            after_content=row["after_content"],
            diff_preview=row["diff_preview"],
            reverted=bool(row["reverted"]),
            created_at=row["created_at"],
        )

    def _row_to_audit(self, row: sqlite3.Row) -> RunAuditRecord:
        return RunAuditRecord(
            id=row["id"],
            session_id=row["session_id"],
            status=row["status"],
            model=row["model"],
            execution_location=row["execution_location"],
            trust_zone=row["trust_zone"],
            num_ctx=row["num_ctx"],
            think_enabled=bool(row["think_enabled"]),
            estimated_input_tokens=row["estimated_input_tokens"],
            trimmed_messages=row["trimmed_messages"],
            cited_memory_ids=json.loads(row["cited_memory_ids_json"] or "[]"),
            excluded_memory_count=row["excluded_memory_count"],
            tool_events=json.loads(row["tool_events_json"] or "[]"),
            prompt_snapshot=json.loads(row["prompt_snapshot_json"] or "[]"),
            ttft_ms=row["ttft_ms"],
            visible_ttft_ms=row["visible_ttft_ms"],
            load_ms=row["load_ms"],
            total_ms=row["total_ms"],
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            error_message=row["error_message"],
            created_at=row["created_at"],
        )

    # --- Sessions ---

    def create_session(
        self,
        title: str = "新对话",
        trust_zone: Literal["local", "mock"] = "local",
        model: str | None = None,
        workspace_dir: str | None = None,
    ) -> SessionRecord:
        now = utc_now_iso()
        session_id = uuid.uuid4().hex[:12]
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO sessions (id, title, mode, trust_zone, model, workspace_dir, created_at, updated_at)
                VALUES (?, ?, 'normal', ?, ?, ?, ?, ?)
                """,
                (session_id, title.strip() or "新对话", trust_zone, model, workspace_dir, now, now),
            )
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return self._row_to_session(row)

    def list_sessions(self, limit: int = 50) -> list[SessionRecord]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_session(r) for r in rows]

    def get_session(self, session_id: str) -> SessionRecord | None:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return self._row_to_session(row) if row else None

    def update_session(
        self,
        session_id: str,
        *,
        title: str | None = None,
        model: str | None = None,
        trust_zone: Literal["local", "mock"] | None = None,
        workspace_dir: str | None = None,
    ) -> SessionRecord | None:
        existing = self.get_session(session_id)
        if not existing:
            return None
        now = utc_now_iso()
        with self._tx() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET title = ?, model = ?, trust_zone = ?, workspace_dir = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    title.strip() if title is not None else existing.title,
                    model if model is not None else existing.model,
                    trust_zone if trust_zone is not None else existing.trust_zone,
                    workspace_dir if workspace_dir is not None else existing.workspace_dir,
                    now,
                    session_id,
                ),
            )
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return self._row_to_session(row)

    def delete_session(self, session_id: str, *, purge_disk: bool = False) -> bool:
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            conn.execute("DELETE FROM audit_runs WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM memory_candidates WHERE source_session_id = ?", (session_id,))
            deleted = cur.rowcount > 0
        if deleted and purge_disk:
            self.vacuum()
        return deleted

    # --- Messages ---

    def add_message(
        self,
        session_id: str,
        role: Literal["user", "assistant"],
        content: str,
        *,
        thinking: str = "",
        status: Literal["completed", "cancelled", "error"] = "completed",
        model: str | None = None,
        execution_location: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MessageRecord:
        now = utc_now_iso()
        message_id = uuid.uuid4().hex[:12]
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    id, session_id, role, content, thinking, status,
                    model, execution_location, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    session_id,
                    role,
                    content,
                    thinking,
                    status,
                    model,
                    execution_location,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    now,
                ),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
        return self._row_to_message(row)

    def list_messages(self, session_id: str) -> list[MessageRecord]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY rowid ASC",
                (session_id,),
            ).fetchall()
        return [self._row_to_message(r) for r in rows]

    def delete_message(self, message_id: str) -> bool:
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM messages WHERE id = ?", (message_id,))
            return cur.rowcount > 0

    def replace_messages_with_compacted(
        self,
        session_id: str,
        summary_text: str,
        keep_tail: int = 4,
    ) -> dict[str, int]:
        msgs = self.list_messages(session_id)
        if len(msgs) <= keep_tail + 1:
            return {"compacted": 0, "kept": len(msgs)}
        older = msgs[:-keep_tail]
        tail = msgs[-keep_tail:]
        now = utc_now_iso()
        digest_id = uuid.uuid4().hex[:12]
        with self._tx() as conn:
            for m in older:
                conn.execute("DELETE FROM messages WHERE id = ?", (m.id,))
            conn.execute(
                """
                INSERT INTO messages (
                    id, session_id, role, content, thinking, status,
                    model, execution_location, metadata_json, created_at
                )
                VALUES (?, ?, 'assistant', ?, '', 'completed', 'harness-compact', '本机上下文压缩', ?, ?)
                """,
                (
                    digest_id,
                    session_id,
                    f"【历史对话压缩摘要（共折叠 {len(older)} 条早期消息）】\n{summary_text}",
                    json.dumps({"compacted_count": len(older)}, ensure_ascii=False),
                    older[0].created_at,
                ),
            )
            for m in tail:
                conn.execute("DELETE FROM messages WHERE id = ?", (m.id,))
            for m in tail:
                conn.execute(
                    """
                    INSERT INTO messages (
                        id, session_id, role, content, thinking, status,
                        model, execution_location, metadata_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        m.id,
                        m.session_id,
                        m.role,
                        m.content,
                        m.thinking,
                        m.status,
                        m.model,
                        m.execution_location,
                        json.dumps(m.metadata, ensure_ascii=False),
                        m.created_at,
                    ),
                )
            conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        return {"compacted": len(older), "kept": len(tail) + 1}

    # --- Memories ---

    def create_memory(
        self,
        content: str,
        *,
        category: MemoryCategory = "preference",
        scope: str = "global",
        source_session_id: str | None = None,
        source_message_id: str | None = None,
        source_note: str = "",
        confidence: float = 1.0,
        origin: MemoryOrigin = "manual",
    ) -> MemoryRecord:
        now = utc_now_iso()
        memory_id = f"mem_{uuid.uuid4().hex[:8]}"
        clean_scope = scope.strip() or "global"
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO memories (
                    id, content, category, scope, enabled,
                    source_session_id, source_message_id, source_note,
                    version, confidence, origin, use_count, last_used_at,
                    previous_content, previous_scope, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, 1, ?, ?, ?, 1, ?, ?, 0, NULL, NULL, NULL, ?, ?)
                """,
                (
                    memory_id,
                    content.strip(),
                    category,
                    clean_scope,
                    source_session_id,
                    source_message_id,
                    source_note.strip(),
                    float(confidence),
                    origin,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row_to_memory(row)

    def list_memories(self, *, only_enabled: bool = False) -> list[MemoryRecord]:
        sql = "SELECT * FROM memories"
        if only_enabled:
            sql += " WHERE enabled = 1"
        sql += " ORDER BY updated_at DESC, rowid DESC"
        with self._tx() as conn:
            rows = conn.execute(sql).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row_to_memory(row) if row else None

    def update_memory(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        category: MemoryCategory | None = None,
        scope: str | None = None,
        enabled: bool | None = None,
        source_note: str | None = None,
        confidence: float | None = None,
        origin: MemoryOrigin | None = None,
    ) -> MemoryRecord | None:
        existing = self.get_memory(memory_id)
        if not existing:
            return None
        new_content = content.strip() if content is not None else existing.content
        new_scope = (scope.strip() or "global") if scope is not None else existing.scope
        new_category = category if category is not None else existing.category
        new_enabled = enabled if enabled is not None else existing.enabled
        new_note = source_note.strip() if source_note is not None else existing.source_note
        new_conf = float(confidence) if confidence is not None else existing.confidence
        new_origin = origin if origin is not None else existing.origin
        content_or_scope_changed = new_content != existing.content or new_scope != existing.scope
        bumped_version = existing.version + 1 if content_or_scope_changed else existing.version
        prev_content = existing.content if content_or_scope_changed else existing.previous_content
        prev_scope = existing.scope if content_or_scope_changed else existing.previous_scope
        now = utc_now_iso()
        with self._tx() as conn:
            conn.execute(
                """
                UPDATE memories
                SET content = ?, category = ?, scope = ?, enabled = ?,
                    source_note = ?, version = ?, confidence = ?, origin = ?,
                    previous_content = ?, previous_scope = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    new_content,
                    new_category,
                    new_scope,
                    1 if new_enabled else 0,
                    new_note,
                    bumped_version,
                    new_conf,
                    new_origin,
                    prev_content,
                    prev_scope,
                    now,
                    memory_id,
                ),
            )
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row_to_memory(row)

    def revert_memory_version(self, memory_id: str) -> MemoryRecord | None:
        existing = self.get_memory(memory_id)
        if not existing or not existing.previous_content:
            return None
        now = utc_now_iso()
        with self._tx() as conn:
            conn.execute(
                """
                UPDATE memories
                SET content = ?, scope = ?, previous_content = NULL, previous_scope = NULL,
                    version = version + 1, updated_at = ?
                WHERE id = ?
                """,
                (
                    existing.previous_content,
                    existing.previous_scope or existing.scope,
                    now,
                    memory_id,
                ),
            )
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row_to_memory(row)

    def record_memory_usage(self, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        now = utc_now_iso()
        with self._tx() as conn:
            for mid in memory_ids:
                conn.execute(
                    "UPDATE memories SET use_count = use_count + 1, last_used_at = ? WHERE id = ?",
                    (now, mid),
                )

    def delete_memory(self, memory_id: str, *, purge_disk: bool = True) -> bool:
        existing = self.get_memory(memory_id)
        if not existing:
            return False
        secret_text = existing.content
        prev_secret = existing.previous_content or ""
        line_re = re.compile(rf"-\s*\[{re.escape(memory_id)}\b[^\n]*")

        with self._tx() as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.execute("DELETE FROM memory_candidates WHERE target_memory_id = ?", (memory_id,))
            deleted = cur.rowcount > 0
            if deleted and purge_disk:
                rows = conn.execute(
                    "SELECT id, cited_memory_ids_json, prompt_snapshot_json FROM audit_runs"
                ).fetchall()
                for row in rows:
                    cited_ids = json.loads(row["cited_memory_ids_json"] or "[]")
                    snapshot = json.loads(row["prompt_snapshot_json"] or "[]")
                    changed = False

                    if memory_id in cited_ids:
                        cited_ids = [cid for cid in cited_ids if cid != memory_id]
                        changed = True

                    for msg in snapshot:
                        content = msg.get("content")
                        if isinstance(content, str):
                            scrubbed = line_re.sub("- [已删除记忆]", content)
                            if secret_text and secret_text in scrubbed:
                                scrubbed = scrubbed.replace(secret_text, "[已删除记忆]")
                            if prev_secret and prev_secret in scrubbed:
                                scrubbed = scrubbed.replace(prev_secret, "[已删除记忆]")
                            if scrubbed != content:
                                msg["content"] = scrubbed
                                changed = True

                    if changed:
                        conn.execute(
                            """
                            UPDATE audit_runs
                            SET cited_memory_ids_json = ?, prompt_snapshot_json = ?
                            WHERE id = ?
                            """,
                            (
                                json.dumps(cited_ids, ensure_ascii=False),
                                json.dumps(snapshot, ensure_ascii=False),
                                row["id"],
                            ),
                        )

                msg_rows = conn.execute(
                    "SELECT id, metadata_json FROM messages WHERE metadata_json LIKE ?",
                    (f"%{memory_id}%",),
                ).fetchall()
                for mrow in msg_rows:
                    meta = json.loads(mrow["metadata_json"] or "{}")
                    if isinstance(meta.get("cited_memories"), list):
                        meta["cited_memories"] = [
                            cm for cm in meta["cited_memories"] if cm.get("id") != memory_id
                        ]
                    conn.execute(
                        "UPDATE messages SET metadata_json = ? WHERE id = ?",
                        (json.dumps(meta, ensure_ascii=False), mrow["id"]),
                    )
        if deleted and purge_disk:
            self.vacuum()
        return deleted

    # --- Memory Candidates (Suggested Memories Awaiting Confirmation) ---

    def create_memory_candidate(
        self,
        *,
        content: str,
        op: CandidateOp = "add",
        target_memory_id: str | None = None,
        category: MemoryCategory = "preference",
        scope: str = "global",
        reason: str = "",
        confidence: float = 0.8,
        source_session_id: str | None = None,
        source_message_id: str | None = None,
    ) -> MemoryCandidateRecord:
        now = utc_now_iso()
        cid = f"cand_{uuid.uuid4().hex[:8]}"
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO memory_candidates (
                    id, op, target_memory_id, content, category, scope,
                    reason, confidence, source_session_id, source_message_id, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    cid,
                    op,
                    target_memory_id,
                    content.strip(),
                    category,
                    scope.strip() or "global",
                    reason.strip(),
                    float(confidence),
                    source_session_id,
                    source_message_id,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM memory_candidates WHERE id = ?", (cid,)).fetchone()
        return self._row_to_candidate(row)

    def list_memory_candidates(self, *, status: str = "pending", limit: int = 30) -> list[MemoryCandidateRecord]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM memory_candidates WHERE status = ? ORDER BY rowid DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        return [self._row_to_candidate(r) for r in rows]

    def get_memory_candidate(self, candidate_id: str) -> MemoryCandidateRecord | None:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM memory_candidates WHERE id = ?", (candidate_id,)).fetchone()
        return self._row_to_candidate(row) if row else None

    def resolve_memory_candidate(
        self,
        candidate_id: str,
        status: Literal["accepted", "dismissed"],
        *,
        purge_on_dismiss: bool = True,
    ) -> bool:
        with self._tx() as conn:
            if status == "dismissed" and purge_on_dismiss:
                cur = conn.execute("DELETE FROM memory_candidates WHERE id = ?", (candidate_id,))
            else:
                cur = conn.execute(
                    "UPDATE memory_candidates SET status = ? WHERE id = ?",
                    (status, candidate_id),
                )
            return cur.rowcount > 0

    # --- File Change Snapshots & Undo ---

    def add_file_change(
        self,
        *,
        session_id: str,
        run_id: str,
        workspace_dir: str,
        rel_path: str,
        action: Literal["create", "edit", "delete"],
        existed_before: bool,
        before_content: str | None,
        after_content: str | None,
        diff_preview: str,
    ) -> FileChangeRecord:
        change_id = f"chg_{uuid.uuid4().hex[:8]}"
        now = utc_now_iso()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO file_changes (
                    id, session_id, run_id, workspace_dir, rel_path, action,
                    existed_before, before_content, after_content, diff_preview,
                    reverted, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    change_id,
                    session_id,
                    run_id,
                    workspace_dir,
                    rel_path,
                    action,
                    1 if existed_before else 0,
                    before_content,
                    after_content,
                    diff_preview,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM file_changes WHERE id = ?", (change_id,)).fetchone()
        return self._row_to_file_change(row)

    def get_file_change(self, change_id: str) -> FileChangeRecord | None:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM file_changes WHERE id = ?", (change_id,)).fetchone()
        return self._row_to_file_change(row) if row else None

    def list_file_changes(self, limit: int = 30) -> list[FileChangeRecord]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM file_changes ORDER BY rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_file_change(r) for r in rows]

    def mark_file_change_reverted(self, change_id: str) -> bool:
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE file_changes SET reverted = 1 WHERE id = ? AND reverted = 0",
                (change_id,),
            )
            return cur.rowcount > 0

    def vacuum(self) -> None:
        conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            conn.execute("VACUUM;")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        finally:
            conn.close()

    # --- Audit Runs ---

    def add_audit_run(self, record: RunAuditRecord) -> None:
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO audit_runs (
                    id, session_id, status, model, execution_location, trust_zone,
                    num_ctx, think_enabled, estimated_input_tokens, trimmed_messages,
                    cited_memory_ids_json, excluded_memory_count, tool_events_json,
                    prompt_snapshot_json, ttft_ms, visible_ttft_ms, load_ms, total_ms,
                    input_tokens, output_tokens, error_message, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.session_id,
                    record.status,
                    record.model,
                    record.execution_location,
                    record.trust_zone,
                    record.num_ctx,
                    1 if record.think_enabled else 0,
                    record.estimated_input_tokens,
                    record.trimmed_messages,
                    json.dumps(record.cited_memory_ids, ensure_ascii=False),
                    record.excluded_memory_count,
                    json.dumps(record.tool_events, ensure_ascii=False),
                    json.dumps(record.prompt_snapshot, ensure_ascii=False),
                    record.ttft_ms,
                    record.visible_ttft_ms,
                    record.load_ms,
                    record.total_ms,
                    record.input_tokens,
                    record.output_tokens,
                    record.error_message,
                    record.created_at,
                ),
            )

    def list_audit_runs(self, *, session_id: str | None = None, limit: int = 30) -> list[RunAuditRecord]:
        with self._tx() as conn:
            if session_id:
                rows = conn.execute(
                    "SELECT * FROM audit_runs WHERE session_id = ? ORDER BY rowid DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_runs ORDER BY rowid DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_audit(r) for r in rows]

    def get_audit_run(self, run_id: str) -> RunAuditRecord | None:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM audit_runs WHERE id = ?", (run_id,)).fetchone()
        return self._row_to_audit(row) if row else None
