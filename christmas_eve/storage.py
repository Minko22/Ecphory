from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from threading import RLock
from contextlib import closing
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from pydantic import BaseModel, Field

from christmas_eve.memory_config import (
    DEFAULT_MEMORY_CONFIG,
    MEMORY_CATEGORY_ORDER,
    MemoryCategory,
    MemoryPolicyConfig,
)

# Serialize upgrade snapshots with deletion, including work in background threads.
BACKUP_LOCK = RLock()

MemoryOrigin = Literal["manual", "auto", "chat_tool"]
CandidateOp = Literal["add", "update", "forget"]
NotebookSourceKind = Literal["document", "text", "note"]
NotebookNoteKind = Literal["note", "summary", "faq", "timeline", "study_guide"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def automatic_session_title(content: str, attachments: list[dict[str, Any]] | None = None) -> str:
    """Use the first user turn only. An attachment-only request gets its filename."""
    text = content.strip().replace("\n", " ")
    if attachments and text in (
        "", "请帮我解析并总结附带文档的主要内容。", "请帮我查看并说明附带图片中的主要内容。",
    ):
        first = attachments[0]
        if isinstance(first, dict) and first.get("name"):
            text = str(first["name"])
    return text[:24].strip() or "新对话"


class SessionRecord(BaseModel):
    id: str
    title: str
    title_is_auto: bool = Field(default=False, exclude=True)
    history_revision: int = Field(default=0, exclude=True)
    mode: Literal["normal", "ephemeral"] = "normal"
    trust_zone: Literal["local", "mock", "cloud"] = "local"
    model: str | None = None
    workspace_dir: str | None = None
    notebook_id: str | None = None
    created_at: str
    updated_at: str


class NotebookRecord(BaseModel):
    id: str
    title: str
    description: str = ""
    instructions: str = ""
    source_count: int = 0
    enabled_source_count: int = 0
    note_count: int = 0
    created_at: str
    updated_at: str


class NotebookSourceRecord(BaseModel):
    id: str
    notebook_id: str
    title: str
    kind: NotebookSourceKind = "text"
    ext: str = ".txt"
    summary: str = ""
    content: str = ""
    char_count: int = 0
    enabled: bool = True
    warnings: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class NotebookNoteRecord(BaseModel):
    id: str
    notebook_id: str
    title: str
    content: str
    kind: NotebookNoteKind = "note"
    pinned: bool = False
    source_message_id: str | None = None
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


CompactionStatus = Literal["active", "superseded", "invalidated", "reverted", "deleted"]


class CompactionRecord(BaseModel):
    id: str
    session_id: str
    version: int = 1
    status: CompactionStatus = "active"
    trigger_mode: Literal["manual", "auto", "rollup"] = "manual"
    summary_text: str
    structured: dict[str, Any] = Field(default_factory=dict)
    start_message_id: str
    end_message_id: str
    covered_message_ids: list[str] = Field(default_factory=list)
    covered_count: int = 0
    parent_compaction_ids: list[str] = Field(default_factory=list)
    model: str = ""
    original_tokens_est: int = 0
    summary_tokens_est: int = 0
    saved_tokens_est: int = 0
    duration_ms: int = 0
    invalidated_reason: str = ""
    created_at: str
    updated_at: str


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
    protected: bool = False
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
    trust_zone: Literal["local", "mock", "cloud"]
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
    title_is_auto INTEGER NOT NULL DEFAULT 0,
    history_revision INTEGER NOT NULL DEFAULT 0,
    mode TEXT NOT NULL DEFAULT 'normal',
    trust_zone TEXT NOT NULL DEFAULT 'local',
    model TEXT,
    workspace_dir TEXT,
    notebook_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notebooks (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    instructions TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notebook_sources (
    id TEXT PRIMARY KEY,
    notebook_id TEXT NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'text',
    ext TEXT NOT NULL DEFAULT '.txt',
    summary TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '',
    char_count INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_notebook_sources_nb
    ON notebook_sources(notebook_id, created_at DESC);

CREATE TABLE IF NOT EXISTS notebook_notes (
    id TEXT PRIMARY KEY,
    notebook_id TEXT NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'note',
    pinned INTEGER NOT NULL DEFAULT 0,
    source_message_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_notebook_notes_nb
    ON notebook_notes(notebook_id, pinned DESC, updated_at DESC);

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

CREATE TABLE IF NOT EXISTS session_compactions (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    version INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'active',
    trigger_mode TEXT NOT NULL DEFAULT 'manual',
    summary_text TEXT NOT NULL,
    structured_json TEXT NOT NULL DEFAULT '{}',
    start_message_id TEXT NOT NULL,
    end_message_id TEXT NOT NULL,
    covered_message_ids_json TEXT NOT NULL DEFAULT '[]',
    covered_count INTEGER NOT NULL DEFAULT 0,
    parent_compaction_ids_json TEXT NOT NULL DEFAULT '[]',
    model TEXT NOT NULL DEFAULT '',
    original_tokens_est INTEGER NOT NULL DEFAULT 0,
    summary_tokens_est INTEGER NOT NULL DEFAULT 0,
    saved_tokens_est INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    invalidated_reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_session_compactions_session
    ON session_compactions(session_id, status, created_at ASC);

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
    protected INTEGER NOT NULL DEFAULT 0,
    use_count INTEGER NOT NULL DEFAULT 0,
    last_used_at TEXT,
    previous_content TEXT,
    previous_scope TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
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


class MemoryCapacityError(ValueError):
    """Adding another record would exceed the configured limit."""


class CompactionStaleError(RuntimeError):
    """Source messages or parent compactions changed while summarization was in progress."""


PORTABLE_UI_PREF_KEYS: frozenset[str] = frozenset(
    {"theme", "send", "memory", "memory_mode", "include_prerelease"}
)


class Storage:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _tx(self, path: Path | None = None) -> Iterator[sqlite3.Connection]:
        if path is not None:
            conn = sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=10.0)
        else:
            conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            # The Windows SQLite build may default to leaving deleted text in free pages.
            conn.execute("PRAGMA secure_delete = ON;")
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
            if "notebook_id" not in sess_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN notebook_id TEXT")
            if "history_revision" not in sess_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN history_revision INTEGER NOT NULL DEFAULT 0")
            if "title_is_auto" not in sess_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN title_is_auto INTEGER NOT NULL DEFAULT 0")
                # Legacy builds did not record renames. Infer only exact old previews,
                # never rewrite an existing title during migration.
                for row in conn.execute("SELECT id, title FROM sessions").fetchall():
                    if row["title"] == self._first_user_title(conn, row["id"]):
                        conn.execute("UPDATE sessions SET title_is_auto=1 WHERE id=?", (row["id"],))
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_notebook ON sessions(notebook_id)")

            mem_cols = {row["name"] for row in conn.execute("PRAGMA table_info(memories)").fetchall()}
            mem_migrations = [
                ("confidence", "REAL NOT NULL DEFAULT 1.0"),
                ("origin", "TEXT NOT NULL DEFAULT 'manual'"),
                ("protected", "INTEGER NOT NULL DEFAULT 0"),
                ("use_count", "INTEGER NOT NULL DEFAULT 0"),
                ("last_used_at", "TEXT"),
                ("previous_content", "TEXT"),
                ("previous_scope", "TEXT"),
            ]
            added_protected = False
            for col_name, col_def in mem_migrations:
                if col_name not in mem_cols:
                    conn.execute(f"ALTER TABLE memories ADD COLUMN {col_name} {col_def}")
                    if col_name == "protected":
                        added_protected = True
            if added_protected:
                # Non-destructively protect existing manual memories on upgrade.
                conn.execute("UPDATE memories SET protected = 1 WHERE origin = 'manual'")

    def _row_to_session(self, row: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            id=row["id"],
            title=row["title"],
            title_is_auto=bool(row["title_is_auto"]),
            history_revision=row["history_revision"],
            mode=row["mode"],
            trust_zone=row["trust_zone"],
            model=row["model"],
            workspace_dir=row["workspace_dir"],
            notebook_id=row["notebook_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_notebook(self, row: sqlite3.Row) -> NotebookRecord:
        keys = set(row.keys())
        return NotebookRecord(
            id=row["id"],
            title=row["title"],
            description=row["description"] or "",
            instructions=row["instructions"] or "",
            source_count=int(row["source_count"]) if "source_count" in keys and row["source_count"] is not None else 0,
            enabled_source_count=(
                int(row["enabled_source_count"])
                if "enabled_source_count" in keys and row["enabled_source_count"] is not None
                else 0
            ),
            note_count=int(row["note_count"]) if "note_count" in keys and row["note_count"] is not None else 0,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_notebook_source(self, row: sqlite3.Row) -> NotebookSourceRecord:
        kind = row["kind"] if row["kind"] in ("document", "text", "note") else "text"
        return NotebookSourceRecord(
            id=row["id"],
            notebook_id=row["notebook_id"],
            title=row["title"],
            kind=kind,
            ext=row["ext"] or ".txt",
            summary=row["summary"] or "",
            content=row["content"] or "",
            char_count=int(row["char_count"] or 0),
            enabled=bool(row["enabled"]),
            warnings=json.loads(row["warnings_json"] or "[]"),
            meta=json.loads(row["meta_json"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_notebook_note(self, row: sqlite3.Row) -> NotebookNoteRecord:
        kind = row["kind"] if row["kind"] in ("note", "summary", "faq", "timeline", "study_guide") else "note"
        return NotebookNoteRecord(
            id=row["id"],
            notebook_id=row["notebook_id"],
            title=row["title"],
            content=row["content"],
            kind=kind,
            pinned=bool(row["pinned"]),
            source_message_id=row["source_message_id"],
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

    def _row_to_compaction(self, row: sqlite3.Row) -> CompactionRecord:
        status = row["status"]
        if status not in ("active", "superseded", "invalidated", "reverted", "deleted"):
            status = "active"
        trig = row["trigger_mode"]
        if trig not in ("manual", "auto", "rollup"):
            trig = "manual"
        covered = json.loads(row["covered_message_ids_json"] or "[]")
        return CompactionRecord(
            id=row["id"],
            session_id=row["session_id"],
            version=int(row["version"] or 1),
            status=status,
            trigger_mode=trig,
            summary_text=row["summary_text"] or "",
            structured=json.loads(row["structured_json"] or "{}"),
            start_message_id=row["start_message_id"] or "",
            end_message_id=row["end_message_id"] or "",
            covered_message_ids=covered,
            covered_count=int(row["covered_count"] or len(covered)),
            parent_compaction_ids=json.loads(row["parent_compaction_ids_json"] or "[]"),
            model=row["model"] or "",
            original_tokens_est=int(row["original_tokens_est"] or 0),
            summary_tokens_est=int(row["summary_tokens_est"] or 0),
            saved_tokens_est=int(row["saved_tokens_est"] or 0),
            duration_ms=int(row["duration_ms"] or 0),
            invalidated_reason=row["invalidated_reason"] or "",
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_memory(self, row: sqlite3.Row) -> MemoryRecord:
        cat = row["category"]
        if cat not in ("profile", "preference", "fact", "project"):
            cat = "preference"
        origin = row["origin"] if row["origin"] in ("manual", "auto", "chat_tool") else "manual"
        keys = set(row.keys())
        protected_val = bool(row["protected"]) if "protected" in keys and row["protected"] is not None else (origin == "manual")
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
            protected=protected_val,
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
        trust_zone: Literal["local", "mock", "cloud"] = "local",
        model: str | None = None,
        workspace_dir: str | None = None,
        notebook_id: str | None = None,
        *,
        title_is_auto: bool | None = None,
    ) -> SessionRecord:
        if title_is_auto is None:
            title_is_auto = title.strip() in ("", "新对话")
        now = utc_now_iso()
        session_id = uuid.uuid4().hex[:12]
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO sessions (id, title, title_is_auto, mode, trust_zone, model, workspace_dir, notebook_id, created_at, updated_at)
                VALUES (?, ?, ?, 'normal', ?, ?, ?, ?, ?, ?)
                """,
                (session_id, title.strip() or "新对话", int(title_is_auto), trust_zone, model, workspace_dir, notebook_id, now, now),
            )
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return self._row_to_session(row)

    def list_sessions(self, limit: int = 50, *, notebook_id: str | None = None) -> list[SessionRecord]:
        with self._tx() as conn:
            if notebook_id is not None:
                rows = conn.execute(
                    "SELECT * FROM sessions WHERE notebook_id = ? ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                    (notebook_id, limit),
                ).fetchall()
            else:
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
        trust_zone: Literal["local", "mock", "cloud"] | None = None,
        workspace_dir: str | None = None,
        notebook_id: str | None = None,
        clear_notebook: bool = False,
    ) -> SessionRecord | None:
        existing = self.get_session(session_id)
        if not existing:
            return None
        now = utc_now_iso()
        next_nb = None if clear_notebook else (notebook_id if notebook_id is not None else existing.notebook_id)
        with self._tx() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET title = COALESCE(?, title),
                    title_is_auto = CASE WHEN ? IS NULL THEN title_is_auto ELSE 0 END,
                    model = ?, trust_zone = ?, workspace_dir = ?, notebook_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    title.strip() if title is not None else None,
                    title,
                    model if model is not None else existing.model,
                    trust_zone if trust_zone is not None else existing.trust_zone,
                    workspace_dir if workspace_dir is not None else existing.workspace_dir,
                    next_nb,
                    now,
                    session_id,
                ),
            )
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return self._row_to_session(row)

    def delete_session(self, session_id: str, *, purge_disk: bool = False) -> bool:
        with self._tx() as conn:
            conn.execute("DELETE FROM session_compactions WHERE session_id = ?", (session_id,))
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            conn.execute("DELETE FROM audit_runs WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM memory_candidates WHERE source_session_id = ?", (session_id,))
            deleted = cur.rowcount > 0
        if deleted and purge_disk:
            self.vacuum()
        return deleted

    @staticmethod
    def _first_user_title(conn: sqlite3.Connection, session_id: str) -> str:
        first = conn.execute(
            "SELECT content, metadata_json FROM messages WHERE session_id=? AND role='user' ORDER BY rowid LIMIT 1",
            (session_id,),
        ).fetchone()
        if first is None:
            return "新对话"
        try:
            attachments = json.loads(first["metadata_json"] or "{}").get("attachments")
        except (ValueError, AttributeError):
            attachments = None
        return automatic_session_title(first["content"], attachments if isinstance(attachments, list) else None)

    def _history_changed(
        self, conn: sqlite3.Connection, session_id: str, affected_since: str, now: str,
    ) -> None:
        # Later snapshots may repeat the original via prior messages, summaries or tool
        # results. Keep timing and usage statistics but discard text from that point on.
        conn.execute(
            """UPDATE audit_runs SET prompt_snapshot_json='[]', tool_events_json='[]', error_message=NULL
               WHERE session_id=? AND created_at>=?""",
            (session_id, affected_since),
        )
        conn.execute(
            """UPDATE sessions SET updated_at=?, history_revision=history_revision+1,
               title=CASE WHEN title_is_auto=1 THEN ? ELSE title END WHERE id=?""",
            (now, self._first_user_title(conn, session_id), session_id),
        )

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
            if role == "user":
                conn.execute(
                    """UPDATE sessions SET title=? WHERE id=? AND title_is_auto=1
                       AND NOT EXISTS (SELECT 1 FROM messages WHERE session_id=? AND role='user' AND id!=?)""",
                    (automatic_session_title(content, (metadata or {}).get("attachments")),
                     session_id, session_id, message_id),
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

    def get_message(self, message_id: str) -> MessageRecord | None:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
        return self._row_to_message(row) if row else None

    def update_message_content(self, message_id: str, new_content: str) -> MessageRecord | None:
        """Edit an existing message and automatically invalidate & scrub any compactions covering it."""
        existing = self.get_message(message_id)
        if not existing:
            return None
        now = utc_now_iso()
        invalidated = 0
        with self._tx() as conn:
            conn.execute(
                "UPDATE messages SET content = ? WHERE id = ?",
                (new_content, message_id),
            )
            self._history_changed(conn, existing.session_id, existing.created_at, now)
            invalidated = self._invalidate_compactions_covering_in_conn(
                conn,
                existing.session_id,
                {message_id},
                reason="历史消息已修改，相关摘要已失效并清理",
                now=now,
            )
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
        if invalidated > 0:
            self.vacuum()
        return self._row_to_message(row) if row else None

    def delete_message(self, message_id: str) -> bool:
        existing = self.get_message(message_id)
        if not existing:
            return False
        now = utc_now_iso()
        invalidated = 0
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM messages WHERE id = ?", (message_id,))
            deleted = cur.rowcount > 0
            if deleted:
                self._history_changed(conn, existing.session_id, existing.created_at, now)
                invalidated = self._invalidate_compactions_covering_in_conn(
                    conn,
                    existing.session_id,
                    {message_id},
                    reason="历史消息已删除，相关摘要已失效并清理",
                    now=now,
                )
        if deleted and invalidated > 0:
            self.vacuum()
        return deleted

    def rewind_session_from_message(
        self,
        session_id: str,
        message_id: str,
        *,
        inclusive: bool = False,
    ) -> dict[str, Any]:
        """
        Rewind a conversation back to a target message (deleting subsequent messages, or also the target if inclusive=True)
        and invalidate & scrub all compactions covering any deleted message or derived from them.
        """
        msgs = self.list_messages(session_id)
        idx = next((i for i, m in enumerate(msgs) if m.id == message_id), -1)
        if idx < 0:
            raise LookupError("找不到指定的历史消息")
        cut_index = idx if inclusive else idx + 1
        to_delete = msgs[cut_index:]
        if not to_delete:
            return {"deleted_count": 0, "invalidated_compactions": 0}
        delete_ids = {m.id for m in to_delete}
        now = utc_now_iso()
        with self._tx() as conn:
            for mid in delete_ids:
                conn.execute("DELETE FROM messages WHERE id = ?", (mid,))
            invalidated = self._invalidate_compactions_covering_in_conn(
                conn,
                session_id,
                delete_ids,
                reason="对话已回退，相关摘要已失效并清理",
                now=now,
            )
            self._history_changed(conn, session_id, to_delete[0].created_at, now)
        if invalidated > 0:
            self.vacuum()
        return {
            "deleted_count": len(delete_ids),
            "invalidated_compactions": invalidated,
        }

    def update_message_metadata(self, message_id: str, patch: dict[str, Any]) -> bool:
        if not message_id or not patch:
            return False
        with self._tx() as conn:
            row = conn.execute("SELECT metadata_json FROM messages WHERE id = ?", (message_id,)).fetchone()
            if not row:
                return False
            meta = json.loads(row["metadata_json"] or "{}")
            meta.update(patch)
            conn.execute(
                "UPDATE messages SET metadata_json = ? WHERE id = ?",
                (json.dumps(meta, ensure_ascii=False), message_id),
            )
            return True

    # --- Lossless Conversation Compactions ---

    def create_compaction(
        self,
        *,
        session_id: str,
        summary_text: str,
        structured: dict[str, Any],
        covered_message_ids: list[str],
        start_message_id: str,
        end_message_id: str,
        model: str,
        trigger_mode: Literal["manual", "auto", "rollup"] = "manual",
        original_tokens_est: int = 0,
        summary_tokens_est: int = 0,
        saved_tokens_est: int = 0,
        duration_ms: int = 0,
        version: int = 1,
        parent_compaction_ids: list[str] | None = None,
        supersede_ids: list[str] | None = None,
    ) -> CompactionRecord:
        now = utc_now_iso()
        cid = f"cmp_{uuid.uuid4().hex[:10]}"
        with self._tx() as conn:
            for old_id in supersede_ids or []:
                conn.execute(
                    "UPDATE session_compactions SET status = 'superseded', updated_at = ? WHERE id = ? AND session_id = ?",
                    (now, old_id, session_id),
                )
            conn.execute(
                """
                INSERT INTO session_compactions (
                    id, session_id, version, status, trigger_mode, summary_text, structured_json,
                    start_message_id, end_message_id, covered_message_ids_json, covered_count,
                    parent_compaction_ids_json, model, original_tokens_est, summary_tokens_est,
                    saved_tokens_est, duration_ms, invalidated_reason, created_at, updated_at
                )
                VALUES (?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?)
                """,
                (
                    cid,
                    session_id,
                    int(version),
                    trigger_mode,
                    summary_text,
                    json.dumps(structured or {}, ensure_ascii=False),
                    start_message_id,
                    end_message_id,
                    json.dumps(covered_message_ids, ensure_ascii=False),
                    len(covered_message_ids),
                    json.dumps(parent_compaction_ids or [], ensure_ascii=False),
                    model,
                    int(original_tokens_est),
                    int(summary_tokens_est),
                    int(saved_tokens_est),
                    int(duration_ms),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM session_compactions WHERE id = ?", (cid,)).fetchone()
        return self._row_to_compaction(row)

    def create_compaction_if_unchanged(
        self,
        *,
        session_id: str,
        expected_trust_zone: str,
        expected_message_ids: list[str],
        expected_fingerprint: str,
        summary_text: str,
        structured: dict[str, Any],
        model: str,
        trigger_mode: Literal["manual", "auto", "rollup"] = "manual",
        original_tokens_est: int = 0,
        summary_tokens_est: int = 0,
        saved_tokens_est: int = 0,
        duration_ms: int = 0,
        version: int = 1,
        parent_compaction_ids: list[str] | None = None,
        supersede_ids: list[str] | None = None,
    ) -> CompactionRecord:
        """
        Atomically verify inside ONE BEGIN IMMEDIATE transaction that:
        1. The session still exists with the expected trust_zone.
        2. expected_message_ids still form a strictly contiguous exact slice in live messages
           with an identical SHA-256 content/role/status/created_at fingerprint.
        3. Every supersede_id compaction is still active.
        4. No other active compaction overlaps expected_message_ids.
        Raises CompactionStaleError and writes NOTHING if any concurrent edit/delete/rewind occurred!
        """
        if not expected_message_ids:
            raise CompactionStaleError("摘要覆盖区间为空，已放弃写入。")
        now = utc_now_iso()
        cid = f"cmp_{uuid.uuid4().hex[:10]}"
        sup_set = set(supersede_ids or [])
        exp_set = set(expected_message_ids)

        with self._tx() as conn:
            conn.execute("BEGIN IMMEDIATE")
            sess_row = conn.execute(
                "SELECT id, trust_zone FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if not sess_row or sess_row["trust_zone"] != expected_trust_zone:
                raise CompactionStaleError("整理期间会话已被删除或变更，已放弃写入旧摘要。")

            msg_rows = conn.execute(
                "SELECT id, role, content, status, created_at FROM messages WHERE session_id = ? ORDER BY rowid ASC",
                (session_id,),
            ).fetchall()
            live_ids = [r["id"] for r in msg_rows]
            try:
                start_pos = live_ids.index(expected_message_ids[0])
            except ValueError as exc:
                raise CompactionStaleError("整理期间历史消息已被删除，已放弃写入旧摘要。") from exc

            end_pos = start_pos + len(expected_message_ids)
            if live_ids[start_pos:end_pos] != expected_message_ids:
                raise CompactionStaleError("整理期间历史消息顺序或区间已变化，已放弃写入旧摘要。")

            live_slice = msg_rows[start_pos:end_pos]
            payload = [
                [r["id"], r["role"], r["content"], r["status"], r["created_at"]]
                for r in live_slice
            ]
            live_fp = hashlib.sha256(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if live_fp != expected_fingerprint:
                raise CompactionStaleError("整理期间原消息内容已被修改，已放弃写入过期摘要。")

            active_rows = conn.execute(
                "SELECT id, status, covered_message_ids_json FROM session_compactions WHERE session_id = ? AND status = 'active'",
                (session_id,),
            ).fetchall()
            active_ids = {r["id"] for r in active_rows}
            if sup_set and not sup_set.issubset(active_ids):
                raise CompactionStaleError("原摘要在重新生成或合并期间已失效或被撤销，已放弃写入。")

            for r in active_rows:
                if r["id"] in sup_set:
                    continue
                other_covered = set(json.loads(r["covered_message_ids_json"] or "[]"))
                if other_covered & exp_set:
                    raise CompactionStaleError("检测到并发生成的重叠摘要，已放弃重复写入。")

            for old_id in supersede_ids or []:
                conn.execute(
                    "UPDATE session_compactions SET status = 'superseded', updated_at = ? WHERE id = ? AND session_id = ?",
                    (now, old_id, session_id),
                )
            conn.execute(
                """
                INSERT INTO session_compactions (
                    id, session_id, version, status, trigger_mode, summary_text, structured_json,
                    start_message_id, end_message_id, covered_message_ids_json, covered_count,
                    parent_compaction_ids_json, model, original_tokens_est, summary_tokens_est,
                    saved_tokens_est, duration_ms, invalidated_reason, created_at, updated_at
                )
                VALUES (?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?)
                """,
                (
                    cid,
                    session_id,
                    int(version),
                    trigger_mode,
                    summary_text,
                    json.dumps(structured or {}, ensure_ascii=False),
                    expected_message_ids[0],
                    expected_message_ids[-1],
                    json.dumps(expected_message_ids, ensure_ascii=False),
                    len(expected_message_ids),
                    json.dumps(parent_compaction_ids or [], ensure_ascii=False),
                    model,
                    int(original_tokens_est),
                    int(summary_tokens_est),
                    int(saved_tokens_est),
                    int(duration_ms),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM session_compactions WHERE id = ?", (cid,)).fetchone()
        return self._row_to_compaction(row)

    def list_compactions(
        self,
        session_id: str,
        *,
        only_active: bool = False,
    ) -> list[CompactionRecord]:
        sql = """
            SELECT c.*
            FROM session_compactions c
            LEFT JOIN messages m ON m.id = c.start_message_id
            WHERE c.session_id = ?
        """
        if only_active:
            sql += " AND c.status = 'active'"
        sql += " ORDER BY COALESCE(m.rowid, 2147483647) ASC, c.rowid ASC"
        with self._tx() as conn:
            rows = conn.execute(sql, (session_id,)).fetchall()
        return [self._row_to_compaction(r) for r in rows]

    def get_compaction(self, compaction_id: str) -> CompactionRecord | None:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM session_compactions WHERE id = ?", (compaction_id,)).fetchone()
        return self._row_to_compaction(row) if row else None

    def update_compaction_status(
        self,
        compaction_id: str,
        status: CompactionStatus,
        *,
        reason: str = "",
    ) -> CompactionRecord | None:
        now = utc_now_iso()
        with self._tx() as conn:
            cur = conn.execute(
                """
                UPDATE session_compactions
                SET status = ?, invalidated_reason = CASE WHEN ? != '' THEN ? ELSE invalidated_reason END, updated_at = ?
                WHERE id = ?
                """,
                (status, reason, reason, now, compaction_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM session_compactions WHERE id = ?", (compaction_id,)).fetchone()
        return self._row_to_compaction(row) if row else None

    def delete_compaction(self, compaction_id: str) -> bool:
        """Delete a summary record while preserving 100% of original messages."""
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM session_compactions WHERE id = ?", (compaction_id,))
            return cur.rowcount > 0

    def invalidate_compactions_for_session(self, session_id: str, *, reason: str) -> int:
        now = utc_now_iso()
        with self._tx() as conn:
            cur = conn.execute(
                """
                UPDATE session_compactions
                SET status = 'invalidated',
                    summary_text = '',
                    structured_json = '{}',
                    summary_tokens_est = 0,
                    saved_tokens_est = 0,
                    invalidated_reason = ?,
                    updated_at = ?
                WHERE session_id = ?
                  AND (status != 'invalidated' OR summary_text != '' OR structured_json != '{}')
                """,
                (reason, now, session_id),
            )
            count = cur.rowcount
        if count > 0:
            self.vacuum()
        return count

    def _invalidate_compactions_covering_in_conn(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        affected_message_ids: set[str],
        *,
        reason: str,
        now: str,
    ) -> int:
        """
        Invalidate AND scrub summary_text / structured_json across ALL compaction statuses
        (active, superseded, reverted, or previously invalidated with leftover text) covering any
        affected message ID OR transitively derived from them via parent_compaction_ids.
        Preserves unaffected summaries and unaffected original messages 100% intact.
        """
        if not affected_message_ids:
            return 0
        rows = conn.execute(
            "SELECT id, status, summary_text, structured_json, covered_message_ids_json, parent_compaction_ids_json "
            "FROM session_compactions WHERE session_id = ?",
            (session_id,),
        ).fetchall()
        to_invalidate: set[str] = set()
        for r in rows:
            covered = set(json.loads(r["covered_message_ids_json"] or "[]"))
            if covered & affected_message_ids:
                to_invalidate.add(r["id"])
        # Cascade transitively to EVERY descendant compaction (rollup / regenerated versions) referencing an affected parent
        changed = True
        while changed and to_invalidate:
            changed = False
            for r in rows:
                if r["id"] in to_invalidate:
                    continue
                parents = set(json.loads(r["parent_compaction_ids_json"] or "[]"))
                if parents & to_invalidate:
                    to_invalidate.add(r["id"])
                    changed = True
        scrubbed_count = 0
        for cid in to_invalidate:
            conn.execute(
                """
                UPDATE session_compactions
                SET status = 'invalidated',
                    summary_text = '',
                    structured_json = '{}',
                    summary_tokens_est = 0,
                    saved_tokens_est = 0,
                    invalidated_reason = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (reason, now, cid),
            )
            scrubbed_count += 1
        return scrubbed_count

    def invalidate_compactions_for_notebook(self, notebook_id: str, *, reason: str) -> int:
        now = utc_now_iso()
        with self._tx() as conn:
            cur = conn.execute(
                """
                UPDATE session_compactions
                SET status = 'invalidated',
                    summary_text = '',
                    structured_json = '{}',
                    summary_tokens_est = 0,
                    saved_tokens_est = 0,
                    invalidated_reason = ?,
                    updated_at = ?
                WHERE session_id IN (SELECT id FROM sessions WHERE notebook_id = ?)
                  AND (status != 'invalidated' OR summary_text != '' OR structured_json != '{}')
                """,
                (reason, now, notebook_id),
            )
            count = cur.rowcount
        if count > 0:
            self.vacuum()
        return count

    def replace_messages_with_compacted(
        self,
        session_id: str,
        summary_text: str,
        keep_tail: int = 4,
    ) -> dict[str, int]:
        raise RuntimeError(
            "破坏性历史压缩已废弃：Ecphory 严禁在压缩时删除原始对话，请使用无损摘要 API。"
        )

    # --- App Settings & Memory Capacity Governance ---

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        with self._tx() as conn:
            row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        now = utc_now_iso()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, str(value), now),
            )

    def get_ui_preferences(self) -> dict[str, str]:
        raw = self.get_setting("ui_preferences")
        if not raw:
            return {}
        try:
            data = json.loads(raw)
        except ValueError:
            return {}
        if not isinstance(data, dict):
            return {}
        return {
            k: str(v)[:40]
            for k, v in data.items()
            if k in PORTABLE_UI_PREF_KEYS and isinstance(v, (str, int, float, bool))
        }

    def set_ui_preferences(self, patch: dict[str, Any]) -> dict[str, str]:
        cur = self.get_ui_preferences()
        for k, v in (patch or {}).items():
            if k in PORTABLE_UI_PREF_KEYS and v is not None:
                cur[k] = str(v)[:40]
        self.set_setting("ui_preferences", json.dumps(cur, ensure_ascii=False))
        return cur

    def get_memory_capacity(self, config: MemoryPolicyConfig = DEFAULT_MEMORY_CONFIG) -> int:
        return self._capacity(self.get_setting("memory_capacity"), config)

    @staticmethod
    def _capacity(raw: str | None, config: MemoryPolicyConfig) -> int:
        if raw is not None:
            try:
                val = int(raw)
                if config.min_capacity_limit <= val <= config.max_capacity_limit:
                    return val
            except ValueError:
                pass
        return config.max_memories_capacity

    def set_memory_capacity(
        self,
        new_limit: int,
        *,
        config: MemoryPolicyConfig = DEFAULT_MEMORY_CONFIG,
    ) -> int:
        """Adjust memory capacity limit without ever auto-deleting existing memories."""
        validated = config.clamp_capacity(int(new_limit))
        self.set_setting("memory_capacity", str(validated))
        return validated

    def get_memory_stats(self, config: MemoryPolicyConfig = DEFAULT_MEMORY_CONFIG) -> dict[str, Any]:
        memories = self.list_memories(only_enabled=False)
        limit = self.get_memory_capacity(config)
        by_category: dict[str, int] = {cat: 0 for cat in MEMORY_CATEGORY_ORDER}
        enabled_count = 0
        protected_count = 0
        over_length_count = 0
        for m in memories:
            if m.category in by_category:
                by_category[m.category] += 1
            if m.enabled:
                enabled_count += 1
            if m.protected:
                protected_count += 1
            if len(m.content) > config.max_memory_chars:
                over_length_count += 1
        base = config.evaluate_capacity(len(memories), limit_override=limit)
        return {
            **base,
            "by_category": by_category,
            "enabled_count": enabled_count,
            "disabled_count": len(memories) - enabled_count,
            "protected_count": protected_count,
            "over_length_count": over_length_count,
        }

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
        protected: bool | None = None,
        config: MemoryPolicyConfig = DEFAULT_MEMORY_CONFIG,
    ) -> MemoryRecord:
        now = utc_now_iso()
        memory_id = f"mem_{uuid.uuid4().hex[:8]}"
        clean_scope = scope.strip() or "global"
        is_protected = (origin == "manual") if protected is None else bool(protected)
        with self._tx() as conn:
            # The count, current limit and insertion must share a write transaction.
            conn.execute("BEGIN IMMEDIATE")
            setting = conn.execute("SELECT value FROM app_settings WHERE key='memory_capacity'").fetchone()
            limit = self._capacity(setting[0] if setting else None, config)
            count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            if count >= limit:
                raise MemoryCapacityError(f"长期记忆已满（{count}/{limit}），请整理记忆或调整容量。")
            conn.execute(
                """
                INSERT INTO memories (
                    id, content, category, scope, enabled,
                    source_session_id, source_message_id, source_note,
                    version, confidence, origin, protected, use_count, last_used_at,
                    previous_content, previous_scope, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, 1, ?, ?, ?, 1, ?, ?, ?, 0, NULL, NULL, NULL, ?, ?)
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
                    1 if is_protected else 0,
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
        protected: bool | None = None,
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
        # Preserve manual protection unless explicitly changed.
        new_protected = existing.protected if protected is None else bool(protected)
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
                    source_note = ?, version = ?, confidence = ?, origin = ?, protected = ?,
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
                    1 if new_protected else 0,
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

    def delete_memory(
        self, memory_id: str, *, purge_disk: bool = True,
        merge: tuple[MemoryRecord, MemoryRecord, str] | None = None,
    ) -> bool:
        existing = self.get_memory(memory_id)
        if not existing:
            return False
        with BACKUP_LOCK:
            if purge_disk:
                # Clean snapshots first so a failed purge can be retried from the live DB.
                folder = self.db_path.parent / "backups"
                if folder.exists():
                    if folder.is_symlink() or folder.is_junction():
                        raise OSError("备份目录已重定向，未执行彻底删除。")
                    for path in folder.iterdir():
                        if not re.fullmatch(
                            r"assistant-(?:pre-update-[\w.-]+-to-[\w.-]+|pre-restore)-\d{8}-\d{6}(?:-[0-9a-f]{4})?\.db",
                            path.name,
                        ):
                            continue
                        if path.is_symlink() or path.stat().st_nlink != 1 or not path.is_file():
                            raise OSError("升级备份不是独立文件，未执行彻底删除。")
                        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories'").fetchone():
                                continue
                            if not db.execute("SELECT 1 FROM memories WHERE id=?", (memory_id,)).fetchone():
                                continue
                        self._remove_memory(memory_id, True, path)
            return self._remove_memory(memory_id, purge_disk, merge=merge)

    def _remove_memory(
        self, memory_id: str, purge_disk: bool, path: Path | None = None, *,
        merge: tuple[MemoryRecord, MemoryRecord, str] | None = None,
    ) -> bool:
        line_re = re.compile(rf"-\s*\[{re.escape(memory_id)}\b[^\n]*")
        with self._tx(path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            if merge:
                # Update the survivor and remove the duplicate in one live DB transaction.
                keep, drop, content = merge
                if drop.id != memory_id or keep.id == drop.id:
                    raise ValueError("无效的合并目标")
                for record in (keep, drop):
                    current = conn.execute("SELECT updated_at FROM memories WHERE id=?", (record.id,)).fetchone()
                    if not current or current[0] != record.updated_at:
                        raise ValueError("记录已变化，请重新预览后合并。")
                conn.execute(
                    """UPDATE memories SET previous_content=content, previous_scope=scope,
                       content=?, version=version+1, protected=?, updated_at=? WHERE id=?""",
                    (content, int(keep.protected or drop.protected), utc_now_iso(), keep.id),
                )
            row = conn.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
            if not row:
                return False
            secret_text = row["content"]
            prev_secret = dict(row).get("previous_content") or ""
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

                # Scrub deleted memory traces from lossless compaction summaries so deleted memory
                # can never resurface via old summaries or residual entities.
                if conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_compactions'"
                ).fetchone():
                    secret_tokens = [
                        tok
                        for tok in re.findall(r"[A-Za-z0-9_-]{6,}", f"{secret_text} {prev_secret}")
                    ]
                    cmp_rows = conn.execute(
                        "SELECT id, status, summary_text, structured_json FROM session_compactions"
                    ).fetchall()
                    now_scrub = utc_now_iso()
                    for crow in cmp_rows:
                        stext = crow["summary_text"] or ""
                        sjson = crow["structured_json"] or "{}"
                        hit = (
                            (secret_text and (secret_text in stext or secret_text in sjson))
                            or (prev_secret and (prev_secret in stext or prev_secret in sjson))
                            or (memory_id in stext or memory_id in sjson)
                            or any(tok in stext or tok in sjson for tok in secret_tokens)
                        )
                        if hit:
                            next_status = "invalidated" if crow["status"] == "active" else crow["status"]
                            redacted_text = "（关联长期记忆已彻底删除，该条历史摘要已清理并失效）"
                            conn.execute(
                                """
                                UPDATE session_compactions
                                SET summary_text = ?, structured_json = '{}', status = ?,
                                    invalidated_reason = '关联长期记忆已彻底删除，摘要已清理并失效',
                                    updated_at = ?
                                WHERE id = ?
                                """,
                                (redacted_text, next_status, now_scrub, crow["id"]),
                            )
        if deleted and purge_disk:
            self.vacuum(path)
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

    def vacuum(self, path: Path | None = None) -> None:
        conn = sqlite3.connect(path or self.db_path, timeout=10.0, isolation_level=None)
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            conn.execute("VACUUM;")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        finally:
            conn.close()

    # --- Audit Runs ---

    def add_audit_run(self, record: RunAuditRecord, *, expected_revision: int | None = None) -> None:
        with self._tx() as conn:
            if expected_revision is not None:
                # An edit, rewind or deletion may have raced in-flight inference.
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT history_revision FROM sessions WHERE id=?", (record.session_id,)
                ).fetchone()
                if not row or row["history_revision"] != expected_revision:
                    return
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

    # --- Notebooks (Grounded Knowledge Notebooks) ---

    _NOTEBOOK_SELECT_SQL = """
        SELECT n.*,
            (SELECT COUNT(*) FROM notebook_sources s WHERE s.notebook_id = n.id) AS source_count,
            (SELECT COUNT(*) FROM notebook_sources s WHERE s.notebook_id = n.id AND s.enabled = 1) AS enabled_source_count,
            (SELECT COUNT(*) FROM notebook_notes nt WHERE nt.notebook_id = n.id) AS note_count
        FROM notebooks n
    """

    def create_notebook(
        self,
        title: str,
        *,
        description: str = "",
        instructions: str = "",
    ) -> NotebookRecord:
        now = utc_now_iso()
        nb_id = f"nb_{uuid.uuid4().hex[:10]}"
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO notebooks (id, title, description, instructions, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (nb_id, title.strip() or "未命名笔记本", description.strip(), instructions.strip(), now, now),
            )
            row = conn.execute(f"{self._NOTEBOOK_SELECT_SQL} WHERE n.id = ?", (nb_id,)).fetchone()
        return self._row_to_notebook(row)

    def list_notebooks(self, limit: int = 100) -> list[NotebookRecord]:
        with self._tx() as conn:
            rows = conn.execute(
                f"{self._NOTEBOOK_SELECT_SQL} ORDER BY n.updated_at DESC, n.rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_notebook(r) for r in rows]

    def get_notebook(self, notebook_id: str) -> NotebookRecord | None:
        with self._tx() as conn:
            row = conn.execute(f"{self._NOTEBOOK_SELECT_SQL} WHERE n.id = ?", (notebook_id,)).fetchone()
        return self._row_to_notebook(row) if row else None

    def update_notebook(
        self,
        notebook_id: str,
        *,
        title: str | None = None,
        description: str | None = None,
        instructions: str | None = None,
    ) -> NotebookRecord | None:
        existing = self.get_notebook(notebook_id)
        if not existing:
            return None
        now = utc_now_iso()
        with self._tx() as conn:
            conn.execute(
                """
                UPDATE notebooks
                SET title = ?, description = ?, instructions = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    title.strip() if title is not None else existing.title,
                    description.strip() if description is not None else existing.description,
                    instructions.strip() if instructions is not None else existing.instructions,
                    now,
                    notebook_id,
                ),
            )
            row = conn.execute(f"{self._NOTEBOOK_SELECT_SQL} WHERE n.id = ?", (notebook_id,)).fetchone()
        return self._row_to_notebook(row)

    def delete_notebook(self, notebook_id: str, *, purge_disk: bool = False) -> bool:
        now = utc_now_iso()
        scrubbed = 0
        with self._tx() as conn:
            # Invalidate & scrub ALL compactions in sessions linked to this notebook before detaching.
            cur_cmp = conn.execute(
                """
                UPDATE session_compactions
                SET status = 'invalidated',
                    summary_text = '',
                    structured_json = '{}',
                    summary_tokens_est = 0,
                    saved_tokens_est = 0,
                    invalidated_reason = '关联笔记本已删除，相关摘要已失效并清理',
                    updated_at = ?
                WHERE session_id IN (SELECT id FROM sessions WHERE notebook_id = ?)
                  AND (status != 'invalidated' OR summary_text != '' OR structured_json != '{}')
                """,
                (now, notebook_id),
            )
            scrubbed = cur_cmp.rowcount
            # Preserve existing chat sessions by detaching them instead of wiping history!
            conn.execute("UPDATE sessions SET notebook_id = NULL WHERE notebook_id = ?", (notebook_id,))
            cur = conn.execute("DELETE FROM notebooks WHERE id = ?", (notebook_id,))
            deleted = cur.rowcount > 0
        if deleted and (purge_disk or scrubbed > 0):
            self.vacuum()
        return deleted

    # --- Notebook Sources ---

    def add_notebook_source(
        self,
        notebook_id: str,
        *,
        title: str,
        content: str,
        kind: NotebookSourceKind = "text",
        ext: str = ".txt",
        summary: str = "",
        warnings: list[str] | None = None,
        meta: dict[str, Any] | None = None,
        enabled: bool = True,
    ) -> NotebookSourceRecord:
        now = utc_now_iso()
        sid = f"src_{uuid.uuid4().hex[:10]}"
        clean_content = content.strip()
        char_count = len(clean_content)
        clean_summary = summary.strip() or f"{char_count} 字"
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO notebook_sources (
                    id, notebook_id, title, kind, ext, summary, content,
                    char_count, enabled, warnings_json, meta_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    notebook_id,
                    title.strip() or "未命名来源",
                    kind,
                    ext or ".txt",
                    clean_summary,
                    clean_content,
                    char_count,
                    1 if enabled else 0,
                    json.dumps(warnings or [], ensure_ascii=False),
                    json.dumps(meta or {}, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, notebook_id))
            row = conn.execute("SELECT * FROM notebook_sources WHERE id = ?", (sid,)).fetchone()
        return self._row_to_notebook_source(row)

    def list_notebook_sources(
        self,
        notebook_id: str,
        *,
        only_enabled: bool = False,
    ) -> list[NotebookSourceRecord]:
        sql = "SELECT * FROM notebook_sources WHERE notebook_id = ?"
        if only_enabled:
            sql += " AND enabled = 1"
        sql += " ORDER BY rowid ASC"
        with self._tx() as conn:
            rows = conn.execute(sql, (notebook_id,)).fetchall()
        return [self._row_to_notebook_source(r) for r in rows]

    def get_notebook_source(self, source_id: str) -> NotebookSourceRecord | None:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM notebook_sources WHERE id = ?", (source_id,)).fetchone()
        return self._row_to_notebook_source(row) if row else None

    def update_notebook_source(
        self,
        source_id: str,
        *,
        title: str | None = None,
        enabled: bool | None = None,
        content: str | None = None,
    ) -> NotebookSourceRecord | None:
        existing = self.get_notebook_source(source_id)
        if not existing:
            return None
        now = utc_now_iso()
        new_title = title.strip() if title is not None else existing.title
        new_enabled = enabled if enabled is not None else existing.enabled
        new_content = content.strip() if content is not None else existing.content
        new_chars = len(new_content)
        new_summary = f"{new_chars} 字" if (content is not None and existing.kind in ("text", "note")) else existing.summary
        with self._tx() as conn:
            conn.execute(
                """
                UPDATE notebook_sources
                SET title = ?, enabled = ?, content = ?, char_count = ?, summary = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_title, 1 if new_enabled else 0, new_content, new_chars, new_summary, now, source_id),
            )
            conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, existing.notebook_id))
            row = conn.execute("SELECT * FROM notebook_sources WHERE id = ?", (source_id,)).fetchone()
        return self._row_to_notebook_source(row)

    def delete_notebook_source(self, source_id: str) -> bool:
        existing = self.get_notebook_source(source_id)
        if not existing:
            return False
        now = utc_now_iso()
        scrubbed = 0
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM notebook_sources WHERE id = ?", (source_id,))
            conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, existing.notebook_id))
            if cur.rowcount > 0:
                cur_cmp = conn.execute(
                    """
                    UPDATE session_compactions
                    SET status = 'invalidated',
                        summary_text = '',
                        structured_json = '{}',
                        summary_tokens_est = 0,
                        saved_tokens_est = 0,
                        invalidated_reason = '笔记本资料已删除，相关摘要已失效并清理',
                        updated_at = ?
                    WHERE session_id IN (SELECT id FROM sessions WHERE notebook_id = ?)
                      AND (status != 'invalidated' OR summary_text != '' OR structured_json != '{}')
                    """,
                    (now, existing.notebook_id),
                )
                scrubbed = cur_cmp.rowcount
            deleted = cur.rowcount > 0
        if deleted and scrubbed > 0:
            self.vacuum()
        return deleted

    # --- Notebook Notes ---

    def create_notebook_note(
        self,
        notebook_id: str,
        *,
        title: str,
        content: str,
        kind: NotebookNoteKind = "note",
        pinned: bool = False,
        source_message_id: str | None = None,
    ) -> NotebookNoteRecord:
        now = utc_now_iso()
        nid = f"note_{uuid.uuid4().hex[:10]}"
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO notebook_notes (
                    id, notebook_id, title, content, kind, pinned, source_message_id, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    nid,
                    notebook_id,
                    title.strip() or "未命名笔记",
                    content.strip(),
                    kind,
                    1 if pinned else 0,
                    source_message_id,
                    now,
                    now,
                ),
            )
            conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, notebook_id))
            row = conn.execute("SELECT * FROM notebook_notes WHERE id = ?", (nid,)).fetchone()
        return self._row_to_notebook_note(row)

    def list_notebook_notes(self, notebook_id: str) -> list[NotebookNoteRecord]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM notebook_notes WHERE notebook_id = ? ORDER BY pinned DESC, updated_at DESC, rowid DESC",
                (notebook_id,),
            ).fetchall()
        return [self._row_to_notebook_note(r) for r in rows]

    def get_notebook_note(self, note_id: str) -> NotebookNoteRecord | None:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM notebook_notes WHERE id = ?", (note_id,)).fetchone()
        return self._row_to_notebook_note(row) if row else None

    def update_notebook_note(
        self,
        note_id: str,
        *,
        title: str | None = None,
        content: str | None = None,
        pinned: bool | None = None,
    ) -> NotebookNoteRecord | None:
        existing = self.get_notebook_note(note_id)
        if not existing:
            return None
        now = utc_now_iso()
        with self._tx() as conn:
            conn.execute(
                """
                UPDATE notebook_notes
                SET title = ?, content = ?, pinned = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    title.strip() if title is not None else existing.title,
                    content.strip() if content is not None else existing.content,
                    1 if (pinned if pinned is not None else existing.pinned) else 0,
                    now,
                    note_id,
                ),
            )
            conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, existing.notebook_id))
            row = conn.execute("SELECT * FROM notebook_notes WHERE id = ?", (note_id,)).fetchone()
        return self._row_to_notebook_note(row)

    def delete_notebook_note(self, note_id: str) -> bool:
        existing = self.get_notebook_note(note_id)
        if not existing:
            return False
        now = utc_now_iso()
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM notebook_notes WHERE id = ?", (note_id,))
            conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, existing.notebook_id))
            return cur.rowcount > 0
