from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
from contextlib import asynccontextmanager
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, model_validator

from christmas_eve.cloud import CloudError, CloudServices, append_tool_results
from christmas_eve.compaction import (
    DEFAULT_COMPACTION_CONFIG,
    CompactionManager,
    CompactionPolicyConfig,
    CompactionTriggerMode,
    looks_like_explicit_history_request,
    search_session_history_messages,
)
from christmas_eve.context import (
    build_context,
    estimate_messages_tokens,
    estimate_tokens,
    select_memories,
    estimate_tool_schemas_tokens,
    sanitize_prompt_snapshot,
    trim_working_messages,
)
from christmas_eve.documents import AttachmentStore, StoredAttachment, parse_bytes, parse_file_path
from christmas_eve.memory import (
    AutoMemoryMode,
    MemoryManager,
    analyze_memory_organization,
    evaluate_extraction_skip,
)
from christmas_eve.memory_config import DEFAULT_MEMORY_CONFIG, MemoryPolicyConfig
from christmas_eve.ollama import MOCK_MODEL_ID, MockModel, Ollama
from christmas_eve.runtime import ModelInfo
from christmas_eve.storage import (
    CompactionStaleError,
    MemoryCategory,
    MemoryRecord,
    MessageRecord,
    NotebookRecord,
    NotebookSourceRecord,
    RunAuditRecord,
    SessionRecord,
    Storage,
    automatic_session_title,
    utc_now_iso,
)
from christmas_eve.tools import (
    BINARY_SNAPSHOT_PREFIX,
    ApprovalMode,
    ToolDefinition,
    ToolEvent,
    ToolPreview,
    ToolRegistry,
    ToolRuntimeContext,
    WorkspaceSandbox,
)

DEFAULT_ENABLED_TOOLS = [
    "update_plan",
    "list_files",
    "read_file",
    "search_files",
    "apply_patch",
    "write_file",
    "create_office_document",
    "delete_file",
    "get_current_time",
    "analyze_text_structure",
    "safe_calculate",
    "analyze_table",
    "search_conversation_history",
]


CLOUD_BASIC = {"get_current_time", "safe_calculate", "analyze_text_structure", "update_plan"}
CLOUD_READS = {"list_files", "search_files", "read_file", "analyze_table"}
CLOUD_WRITES = {"write_file", "apply_patch", "delete_file", "create_office_document"}


class HarnessRequest(BaseModel):
    cloud_memory: bool = Field(default=False, strict=True)
    cloud_tools: bool = Field(default=False, strict=True)
    cloud_consent: str | None = Field(default=None, max_length=200)
    session_id: str | None = None
    notebook_id: str | None = None
    ephemeral: bool = False
    model: str = Field(min_length=1, max_length=200)
    message: str = Field(default="", max_length=16000)
    attachment_ids: list[str] = Field(default_factory=list, max_length=10)
    num_ctx: int = Field(default=8192, ge=2048, le=65536)
    reserve_output_tokens: int = Field(default=1024, ge=256, le=8192)
    think: bool = False
    use_memory: bool = True
    task_scope: str | None = Field(default=None, max_length=60)
    one_time_instruction: str = Field(default="", max_length=1000)
    approval_mode: ApprovalMode = "suggest"
    workspace_dir: str | None = Field(default=None, max_length=400)
    enabled_tools: list[str] = Field(default_factory=lambda: list(DEFAULT_ENABLED_TOOLS))
    approved_tools: list[str] = Field(default_factory=list)
    max_tool_calls: int = Field(default=8, ge=0, le=12)
    timeout_s: float = Field(default=180.0, ge=5.0, le=600.0)
    approval_timeout_s: float = Field(default=300.0, ge=5.0, le=900.0)

    @model_validator(mode="after")
    def check_message_or_attachments(self):
        if not self.message.strip() and not self.attachment_ids:
            raise ValueError("消息内容和附件不能同时为空")
        return self


class FileConflictError(Exception):
    """Raised when reverting a file would overwrite changes made after the AI edit."""


def _is_forbidden_workspace_root(path: Path, *, protected_db: Path | None = None) -> bool:
    """Prevent selecting OS/system directories, user home root, bare drives, or the app's own DB directory."""
    resolved = path.resolve()
    # Bare drive root or filesystem root (e.g. C:\ or /)
    if resolved == resolved.parent:
        return True
    # Block the OS user's entire home directory root (subfolders like Documents/Project are still allowed).
    try:
        if resolved == Path.home().resolve():
            return True
    except RuntimeError:
        pass
    # Block the assistant's own database directory and any ancestor containing assistant.db (e.g. data/ or repo root).
    if protected_db is not None:
        db_resolved = protected_db.resolve()
        if resolved == db_resolved.parent or resolved in db_resolved.parents:
            return True
    parts_lower = [p.lower() for p in resolved.parts]
    # Block Windows OS / Program directories and Unix system roots.
    win_blocked = {"windows", "program files", "program files (x86)", "programdata", "system32"}
    if len(parts_lower) >= 2 and parts_lower[1] in win_blocked:
        return True
    if len(parts_lower) == 2 and parts_lower[1] == "users":
        return True
    return False


@dataclass
class PendingApproval:
    id: str
    run_id: str
    tool_name: str
    label: str
    risk_level: str
    summary: str
    diff_preview: str
    rel_path: str | None
    arguments: dict[str, Any]
    event: asyncio.Event = field(default_factory=asyncio.Event)
    approved: bool = False
    note: str = ""


class EphemeralStore:
    """Pure in-memory store for temporary conversations. Never persisted to SQLite."""

    def __init__(self) -> None:
        self.sessions: dict[str, SessionRecord] = {}
        self.messages: dict[str, list[MessageRecord]] = {}

    def create(
        self,
        trust_zone: Literal["local", "mock", "cloud"],
        model: str | None = None,
        workspace_dir: str | None = None,
    ) -> SessionRecord:
        now = utc_now_iso()
        sid = f"eph_{uuid.uuid4().hex[:10]}"
        rec = SessionRecord(
            id=sid,
            title="临时对话（不留长期记忆）",
            mode="ephemeral",
            trust_zone=trust_zone,
            model=model,
            workspace_dir=workspace_dir,
            created_at=now,
            updated_at=now,
        )
        self.sessions[sid] = rec
        self.messages[sid] = []
        return rec

    def get(self, sid: str) -> SessionRecord | None:
        return self.sessions.get(sid)

    def list_messages(self, sid: str) -> list[MessageRecord]:
        return list(self.messages.get(sid, []))

    def add_message(
        self,
        sid: str,
        role: Literal["user", "assistant"],
        content: str,
        *,
        thinking: str = "",
        status: Literal["completed", "cancelled", "error"] = "completed",
        model: str | None = None,
        execution_location: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MessageRecord:
        msg = MessageRecord(
            id=f"em_{uuid.uuid4().hex[:10]}",
            session_id=sid,
            role=role,
            content=content,
            thinking=thinking,
            status=status,
            model=model,
            execution_location=execution_location,
            metadata=metadata or {},
            created_at=utc_now_iso(),
        )
        self.messages.setdefault(sid, []).append(msg)
        if sid in self.sessions:
            self.sessions[sid].updated_at = msg.created_at
            if model:
                self.sessions[sid].model = model
        return msg

    def delete(self, sid: str) -> bool:
        self.messages.pop(sid, None)
        return self.sessions.pop(sid, None) is not None

    def delete_message(self, sid: str, message_id: str) -> bool:
        msgs = self.messages.get(sid)
        if not msgs:
            return False
        before = len(msgs)
        self.messages[sid] = [m for m in msgs if m.id != message_id]
        return len(self.messages[sid]) < before


class AgentHarness:
    """
    Codex-style Local Agent Harness:
    - Multi-step Plan -> Discover -> Patch/Write -> Observe autonomous loop with loop detection
    - Hard workspace sandbox with automatic AGENTS.md discovery
    - Interactive pause-and-resume approval gate with unified diff preview (suggest / auto_edit / full_auto)
    - Automatic file snapshots + 1-click Undo
    - Context budget trimming + 1-click compaction + controllable hard-deletable memory
    - Zero silent fallback, serial GPU lock, real cancellation, and full run traces
    """

    def __init__(
        self,
        *,
        storage: Storage,
        ollama: Ollama,
        mock_model: MockModel,
        tools: ToolRegistry,
        default_workspace: Path | None = None,
        system_prompt: str = "",
        safe_mode: bool = False,
        memory_config: MemoryPolicyConfig | None = None,
        compaction_config: CompactionPolicyConfig | None = None,
    ) -> None:
        self.storage = storage
        self.ollama = ollama
        self.mock_model = mock_model
        self.tools = tools
        self.default_workspace = Path(default_workspace or tools.default_workspace).resolve()
        self.default_workspace.mkdir(parents=True, exist_ok=True)
        self.system_prompt = system_prompt
        self.safe_mode = bool(safe_mode)
        self.cloud = None if safe_mode else CloudServices(storage.db_path.parent / "cloud-keys")
        self.memory_config = memory_config or DEFAULT_MEMORY_CONFIG
        self.compaction_config = compaction_config or DEFAULT_COMPACTION_CONFIG
        self.ephemeral = EphemeralStore()
        self.attachments = AttachmentStore()
        self.memory_manager = MemoryManager(
            storage=storage,
            ollama=ollama,
            mock_model=mock_model,
            config=self.memory_config,
        )
        self.compaction_manager = CompactionManager(
            storage=storage,
            ollama=ollama,
            mock_model=mock_model,
            config=self.compaction_config,
        )
        self._lock = asyncio.Lock()
        self._active_runs: dict[str, asyncio.Event] = {}
        self._pending_approvals: dict[str, PendingApproval] = {}
        self._extract_cancel_event: asyncio.Event | None = None
        self._running_extraction: asyncio.Task | None = None
        self._deferred_extractions: deque[dict[str, Any]] = deque(
            maxlen=self.memory_config.extraction_max_deferred_queue
        )
        self._deferred_keys: set[str] = set()
        self._compaction_cancel_event: asyncio.Event | None = None
        self._running_compaction: asyncio.Task | None = None
        self._deferred_compactions: dict[str, dict[str, Any]] = {}
        self._last_auto_compact_at: dict[str, float] = {}
        self._compaction_statuses: dict[str, dict[str, Any]] = {}
        self._idle_resume_task: asyncio.Task | None = None
        self._extraction_statuses: dict[str, dict[str, Any]] = {}

    def parse_and_store_upload(self, filename: str, data: bytes) -> StoredAttachment:
        doc = parse_bytes(data, filename)
        keep_raw = doc.ext in (".xlsx", ".csv", ".tsv", ".pdf") or doc.kind == "image"
        return self.attachments.add(doc, source="upload", raw_bytes=data if keep_raw else None)

    def attach_workspace_file(self, rel_path: str, workspace_dir: str | None = None) -> StoredAttachment:
        ws = self.resolve_workspace(workspace_dir)
        target, rel = ws.resolve_path(rel_path)
        if not target.is_file():
            raise LookupError(f"工作区文件不存在：{rel}")
        doc = parse_file_path(target)
        keep_raw = doc.ext in (".xlsx", ".csv", ".tsv", ".pdf") or doc.kind == "image"
        raw = target.read_bytes() if keep_raw and target.stat().st_size <= 20 * 1024 * 1024 else None
        return self.attachments.add(doc, source="workspace", workspace_rel_path=rel, raw_bytes=raw)

    def store_ocr_text_as_attachment(self, filename: str, text: str, *, summary: str = "", meta: dict[str, Any] | None = None) -> StoredAttachment:
        from christmas_eve.documents import ParsedDocument

        clean_name = Path(filename).stem + "-OCR识别.txt"
        doc = ParsedDocument(
            filename=clean_name,
            ext=".txt",
            kind="text",
            mime_type="text/plain",
            size_bytes=len(text.encode("utf-8")),
            text=text,
            truncated=False,
            summary=summary or f"本地 OCR 识别文字 · {len(text)} 字",
            warnings=["本内容来自本地 OCR 文字识别，不等同于完整的图片视觉理解能力。"],
            meta=meta or {"ocr": True},
        )
        return self.attachments.add(doc, source="upload")

    def get_attachment(self, attachment_id: str) -> StoredAttachment | None:
        return self.attachments.get(attachment_id)

    def delete_attachment(self, attachment_id: str) -> bool:
        return self.attachments.delete(attachment_id)

    def add_notebook_file_source(self, notebook_id: str, filename: str, data: bytes) -> NotebookSourceRecord:
        nb = self.storage.get_notebook(notebook_id)
        if not nb:
            raise LookupError("找不到指定的笔记本")
        parsed = parse_bytes(data, filename)
        if parsed.kind == "image":
            raise ValueError(
                "笔记本资料库用于长期沉淀文档与文字来源（Word/Excel/PPT/PDF/CSV/文本）；图片请直接在对话框中拖入或粘贴，配合视觉模型识别。"
            )
        if not parsed.text.strip():
            raise ValueError(f"未能从「{parsed.filename}」中提取到有效文本内容。")
        return self.storage.add_notebook_source(
            notebook_id,
            title=parsed.filename,
            content=parsed.text,
            kind="document" if parsed.kind == "document" else "text",
            ext=parsed.ext,
            summary=parsed.summary,
            warnings=parsed.warnings,
            meta=parsed.meta,
        )

    def add_notebook_workspace_source(
        self,
        notebook_id: str,
        rel_path: str,
        workspace_dir: str | None = None,
    ) -> NotebookSourceRecord:
        nb = self.storage.get_notebook(notebook_id)
        if not nb:
            raise LookupError("找不到指定的笔记本")
        ws = self.resolve_workspace(workspace_dir)
        target, rel = ws.resolve_path(rel_path)
        if not target.is_file():
            raise LookupError(f"工作区文件不存在：{rel}")
        parsed = parse_file_path(target)
        if parsed.kind == "image":
            raise ValueError("图片暂不支持作为文本资料存入笔记本，请在预览中点「附带到对话」配合视觉模型查看。")
        if not parsed.text.strip():
            raise ValueError(f"未能从「{rel}」中提取到有效文本内容。")
        meta = dict(parsed.meta)
        meta["workspace_rel_path"] = rel
        return self.storage.add_notebook_source(
            notebook_id,
            title=rel,
            content=parsed.text,
            kind="document" if parsed.kind == "document" else "text",
            ext=parsed.ext,
            summary=parsed.summary,
            warnings=parsed.warnings,
            meta=meta,
        )

    def promote_note_to_source(self, notebook_id: str, note_id: str) -> NotebookSourceRecord:
        nb = self.storage.get_notebook(notebook_id)
        if not nb:
            raise LookupError("找不到指定的笔记本")
        note = self.storage.get_notebook_note(note_id)
        if not note or note.notebook_id != notebook_id:
            raise LookupError("找不到该笔记卡片")
        return self.storage.add_notebook_source(
            notebook_id,
            title=f"笔记 · {note.title}",
            content=note.content,
            kind="note",
            ext=".md",
            summary=f"来自笔记本笔记 · {len(note.content)} 字",
            meta={"promoted_from_note_id": note.id},
        )

    def get_memory_stats(self) -> dict[str, Any]:
        return self.storage.get_memory_stats(self.memory_config)

    def set_memory_capacity(self, new_limit: int) -> dict[str, Any]:
        self.storage.set_memory_capacity(new_limit, config=self.memory_config)
        return self.get_memory_stats()

    def organize_memories(self) -> dict[str, Any]:
        memories = self.storage.list_memories(only_enabled=False)
        return {
            "stats": self.get_memory_stats(),
            **analyze_memory_organization(memories, config=self.memory_config),
        }

    def merge_memories(
        self,
        keep_id: str,
        remove_ids: list[str],
        *,
        merged_content: str | None = None,
        confirmed: bool = False,
        versions: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        if not confirmed or not merged_content or not merged_content.strip():
            raise ValueError("请先预览合并结果并确认。")
        if len(remove_ids) != 1 or remove_ids[0] == keep_id:
            raise ValueError("每次只能确认合并两条不同的记忆。")
        keep = self.storage.get_memory(keep_id)
        drop = self.storage.get_memory(remove_ids[0])
        if not keep or not drop:
            raise LookupError("记忆已不存在，请刷新。")
        if not versions or any(versions.get(m.id) != m.updated_at for m in (keep, drop)):
            raise ValueError("记忆已变化，请重新预览后再合并。")
        content = merged_content.strip()
        if len(content) > self.memory_config.max_memory_chars:
            raise ValueError(f"合并结果不能超过 {self.memory_config.max_memory_chars} 字。")
        if not self.storage.delete_memory(drop.id, merge=(keep, drop, content)):
            raise LookupError("记忆已不存在，请刷新。")
        updated = self.storage.get_memory(keep.id)
        return {"memory": updated.model_dump(), "removed_count": 1, "stats": self.get_memory_stats()}

    def get_extraction_status(self, message_id: str) -> dict[str, Any] | None:
        # Cache identifiers only. Deleted, paused or superseded records cannot reappear via polling.
        cached = self._extraction_statuses.get(message_id)
        if cached is None:
            return None
        result = dict(cached)
        applied = []
        for op, mid, version in result.pop("_records"):
            record = self.storage.get_memory(mid)
            if record and record.enabled and record.version == version:
                applied.append({"op": op, "memory": record.model_dump(), "previous_content": record.previous_content})
        candidates = []
        for cid in result.pop("_candidates"):
            c = self.storage.get_memory_candidate(cid)
            if c and c.status == "pending":
                target = self.storage.get_memory(c.target_memory_id) if c.target_memory_id else None
                if not c.target_memory_id or (target and target.enabled):
                    candidates.append(c.model_dump())
        result.update(applied=applied, candidates=candidates, capacity_status=self.get_memory_stats())
        return result

    def _record_extraction_status(self, message_id: str | None, payload: dict[str, Any]) -> None:
        summary = {
            "status": payload.get("status") or ("skipped" if payload.get("skipped") else "completed"),
            "duration_ms": payload.get("duration_ms", 0),
            "skip_reason": payload.get("skip_reason", ""),
            "applied_count": len(payload.get("applied") or []),
            "candidate_count": len(payload.get("candidates") or []),
            "candidate_memories_sent": payload.get("candidate_memories_sent", 0),
            "prompt_tokens_estimated": payload.get("prompt_tokens_estimated", 0),
            "capacity_blocked": bool(payload.get("capacity_blocked")),
            "capacity_message": payload.get("capacity_message", ""),
        }
        if message_id:
            if len(self._extraction_statuses) >= 120:
                oldest = next(iter(self._extraction_statuses))
                self._extraction_statuses.pop(oldest, None)
            self._extraction_statuses[message_id] = {
                **summary,
                "_records": [(item["op"], item["memory"]["id"], item["memory"]["version"])
                             for item in payload.get("applied", []) if item.get("memory")],
                "_candidates": [c["id"] for c in payload.get("candidates", [])],
            }
            self.storage.update_message_metadata(message_id, {"memory_extraction": summary})

    def _preempt_background_extraction(self) -> None:
        """Immediately yield GPU & lock from any background task (memory extraction or auto-compaction) to main chat."""
        if self._extract_cancel_event is not None:
            self._extract_cancel_event.set()
        # Also interrupt the wait for the first response headers, before Ollama yields tokens.
        if self._running_extraction is not None:
            self._running_extraction.cancel()
        if self._compaction_cancel_event is not None:
            self._compaction_cancel_event.set()
        if self._running_compaction is not None:
            self._running_compaction.cancel()

    def _enqueue_deferred_extraction(self, task_spec: dict[str, Any]) -> None:
        dedup_key = task_spec.get("message_id") or f"{task_spec.get('session_id')}:{task_spec.get('user_message', '')[:80]}"
        if dedup_key in self._deferred_keys:
            return
        if len(self._deferred_extractions) >= self._deferred_extractions.maxlen:
            dropped = self._deferred_extractions.popleft()
            self._deferred_keys.discard(dropped.get("_dedup_key", ""))
            self._record_extraction_status(dropped.get("message_id"), {
                "status": "error", "skip_reason": "后台队列已满，请重新提交要记住的内容。",
            })
        task_spec = {**task_spec, "_dedup_key": dedup_key}
        self._deferred_keys.add(dedup_key)
        self._deferred_extractions.append(task_spec)

    def _enqueue_deferred_compaction(self, spec: dict[str, Any]) -> None:
        sid = spec.get("session_id")
        if not sid or self.is_ephemeral_session(sid):
            return
        self._deferred_compactions[sid] = spec

    def _schedule_idle_resume(self) -> None:
        if (not self._deferred_extractions and not self._deferred_compactions) or self._active_runs:
            return
        if self._idle_resume_task is not None and not self._idle_resume_task.done():
            return

        async def _drain_when_idle() -> None:
            try:
                await asyncio.sleep(self.memory_config.extraction_retry_idle_ms / 1000.0)
                while (self._deferred_extractions or self._deferred_compactions) and not self._active_runs:
                    if self._lock.locked():
                        await asyncio.sleep(0.3)
                        continue
                    if self._deferred_extractions:
                        spec = self._deferred_extractions.popleft()
                        self._deferred_keys.discard(spec.get("_dedup_key", ""))
                        res = await self.extract_memories_for_turn(
                            user_message=spec["user_message"],
                            assistant_reply=spec["assistant_reply"],
                            model=spec["model"],
                            num_ctx=spec["num_ctx"],
                            mode=spec["mode"],
                            session_id=spec.get("session_id"),
                            message_id=spec.get("message_id"),
                            debounce_ms=0,
                        )
                        if res.get("status") == "preempted_deferred":
                            break
                        continue
                    if self._deferred_compactions:
                        sid, cspec = next(iter(self._deferred_compactions.items()))
                        self._deferred_compactions.pop(sid, None)
                        cres = await self.run_background_compaction(
                            session_id=sid,
                            model=cspec["model"],
                            num_ctx=cspec["num_ctx"],
                            debounce_ms=0,
                        )
                        if cres.get("status") == "preempted_deferred":
                            break
            except asyncio.CancelledError:
                return

        self._idle_resume_task = asyncio.create_task(_drain_when_idle())

    async def extract_memories_for_turn(
        self,
        *,
        user_message: str,
        assistant_reply: str,
        model: str,
        num_ctx: int = 8192,
        mode: AutoMemoryMode = "auto",
        session_id: str | None = None,
        message_id: str | None = None,
        debounce_ms: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        session = self.storage.get_session(session_id) if session_id and not self.is_ephemeral_session(session_id) else None
        if model.startswith("cloud:") or (session and session.trust_zone == "cloud"):
            return {"status": "skipped", "applied": [], "candidates": [], "skipped": True,
                    "skip_reason": "云端对话不提取本机记忆", "duration_ms": 0}
        if mode == "manual":
            res = {
                "status": "skipped",
                "applied": [],
                "candidates": [],
                "skipped": True,
                "skip_reason": "当前为仅手动添加模式",
                "duration_ms": 0,
                "candidate_memories_sent": 0,
                "prompt_tokens_estimated": 0,
                "capacity_blocked": False,
                "capacity_message": "",
                "capacity_status": self.get_memory_stats(),
            }
            self._record_extraction_status(message_id, res)
            return res

        if self.is_ephemeral_session(session_id):
            res = {
                "status": "skipped",
                "applied": [],
                "candidates": [],
                "skipped": True,
                "skip_reason": "临时对话不写入长期记忆",
                "duration_ms": 0,
                "candidate_memories_sent": 0,
                "prompt_tokens_estimated": 0,
                "capacity_blocked": False,
                "capacity_message": "",
                "capacity_status": self.get_memory_stats(),
            }
            return res

        should_skip, skip_reason = evaluate_extraction_skip(user_message)
        if should_skip:
            res = {
                "status": "skipped",
                "applied": [],
                "candidates": [],
                "skipped": True,
                "skip_reason": skip_reason,
                "duration_ms": int((time.perf_counter() - t0) * 1000),
                "candidate_memories_sent": 0,
                "prompt_tokens_estimated": 0,
                "capacity_blocked": False,
                "capacity_message": "",
                "capacity_status": self.get_memory_stats(),
            }
            self._record_extraction_status(message_id, res)
            return res

        task_spec = {
            "user_message": user_message,
            "assistant_reply": assistant_reply,
            "model": model,
            "num_ctx": num_ctx,
            "mode": mode,
            "session_id": session_id,
            "message_id": message_id,
        }

        def _defer(reason: str) -> dict[str, Any]:
            self._enqueue_deferred_extraction(task_spec)
            self._schedule_idle_resume()
            deferred_res = {
                "status": "preempted_deferred",
                "applied": [],
                "candidates": [],
                "skipped": False,
                "skip_reason": reason,
                "duration_ms": int((time.perf_counter() - t0) * 1000),
                "candidate_memories_sent": 0,
                "prompt_tokens_estimated": 0,
                "capacity_blocked": False,
                "capacity_message": "",
                "capacity_status": self.get_memory_stats(),
            }
            self._record_extraction_status(message_id, deferred_res)
            return deferred_res

        # If a main chat is already running or waiting on GPU, yield immediately and defer to idle time.
        if self._active_runs or self._lock.locked():
            return _defer("主对话优先，后台记忆提炼已主动让路，空闲时自动补做")

        cancel_ev = asyncio.Event()
        self._extract_cancel_event = cancel_ev

        # Lightweight debounce so rapid follow-ups preempt without even touching Ollama.
        wait_ms = self.memory_config.extraction_debounce_ms if debounce_ms is None else max(0, int(debounce_ms))
        if wait_ms > 0:
            try:
                await asyncio.wait_for(cancel_ev.wait(), timeout=wait_ms / 1000.0)
                return _defer("检测到你连续追问，后台记忆提炼已让路并将在空闲时补做")
            except TimeoutError:
                pass

        if cancel_ev.is_set() or self._active_runs or self._lock.locked():
            return _defer("主对话优先，后台记忆提炼已主动让路，空闲时自动补做")

        session_title = ""
        if session_id:
            sess = self.storage.get_session(session_id)
            if sess:
                session_title = sess.title

        try:
            _, model_info = await self._resolve_model(model)
        except (ConnectionError, LookupError) as exc:
            res = {
                "status": "error",
                "applied": [],
                "candidates": [],
                "skipped": True,
                "skip_reason": "后台提炼无法连接指定模型，请检查模型状态。",
                "duration_ms": int((time.perf_counter() - t0) * 1000),
                "candidate_memories_sent": 0,
                "prompt_tokens_estimated": 0,
                "capacity_blocked": False,
                "capacity_message": "",
                "capacity_status": self.get_memory_stats(),
            }
            self._record_extraction_status(message_id, res)
            return res

        try:
            async with self._lock:
                if cancel_ev.is_set() or self._active_runs:
                    return _defer("检测到新对话开始，后台记忆提炼已主动让路，空闲时补做")
                async with asyncio.timeout(45.0):
                    self._running_extraction = asyncio.create_task(self.memory_manager.extract_and_apply(
                        user_message=user_message,
                        assistant_reply=assistant_reply,
                        model_id=model_info.id,
                        num_ctx=num_ctx,
                        mode=mode,
                        session_id=session_id,
                        session_title=session_title,
                        message_id=message_id,
                        capabilities=model_info.capabilities,
                        cancel_event=cancel_ev,
                    ))
                    try:
                        res = await self._running_extraction
                    finally:
                        self._running_extraction = None
                    self._record_extraction_status(message_id, res)
                    return res
        except asyncio.CancelledError:
            return _defer("检测到你连续追问，后台记忆提炼已中断让路，空闲时自动补做")
        except Exception as exc:
            res = {
                "status": "error",
                "applied": [],
                "candidates": [],
                "skipped": True,
                "skip_reason": f"后台记忆提炼未完成（{type(exc).__name__}），请检查模型连接或返回格式。",
                "duration_ms": int((time.perf_counter() - t0) * 1000),
                "candidate_memories_sent": 0,
                "prompt_tokens_estimated": 0,
                "capacity_blocked": False,
                "capacity_message": "",
                "capacity_status": self.get_memory_stats(),
            }
            self._record_extraction_status(message_id, res)
            return res
        finally:
            if self._extract_cancel_event is cancel_ev:
                self._extract_cancel_event = None

    def accept_memory_candidate(
        self,
        candidate_id: str,
        *,
        content: str | None = None,
        category: MemoryCategory | None = None,
        scope: str | None = None,
    ) -> dict[str, Any]:
        cand = self.storage.get_memory_candidate(candidate_id)
        if not cand or cand.status != "pending":
            raise LookupError("找不到该待确认记忆建议，或已被处理")
        if self.is_ephemeral_session(cand.source_session_id):
            self.storage.resolve_memory_candidate(candidate_id, "dismissed", purge_on_dismiss=True)
            raise ValueError("临时对话禁止写入长期记忆")

        final_content = (content if content is not None else cand.content).strip()
        final_category: MemoryCategory = category or cand.category
        final_scope = (scope if scope is not None else cand.scope).strip() or "global"
        note = f"确认自动建议（{cand.reason or '对话提炼'}）"

        if cand.op in ("forget", "update"):
            target = self.storage.get_memory(cand.target_memory_id) if cand.target_memory_id else None
            if not target or not target.enabled or target.updated_at > cand.created_at:
                raise ValueError("目标记忆已变化或暂停，请忽略旧建议后重新操作。")
        if cand.op == "forget" and cand.target_memory_id:
            deleted = self.storage.delete_memory(cand.target_memory_id, purge_disk=True)
            self.storage.resolve_memory_candidate(candidate_id, "accepted")
            return {
                "op": "forget",
                "deleted_memory_id": cand.target_memory_id,
                "deleted": deleted,
                "candidate_id": candidate_id,
            }

        if cand.op == "update" and cand.target_memory_id:
            if len(final_content) > self.memory_config.max_memory_chars:
                raise ValueError(f"单条记忆长度不能超过 {self.memory_config.max_memory_chars} 字。")
            updated = self.storage.update_memory(
                cand.target_memory_id,
                content=final_content,
                category=final_category,
                scope=final_scope,
                source_note=note,
                confidence=cand.confidence,
                origin=target.origin if target.protected else "auto",
            )
            if updated:
                self.storage.resolve_memory_candidate(candidate_id, "accepted")
                return {
                    "op": "update",
                    "memory": updated.model_dump(),
                    "candidate_id": candidate_id,
                }

        stats = self.get_memory_stats()
        if not stats["can_add"]:
            raise ValueError(
                f"长期记忆已达容量上限（{stats['used']}/{stats['limit']}），无法继续新增；请先整理记忆或调高容量上限。"
            )
        if len(final_content) > self.memory_config.max_memory_chars:
            raise ValueError(f"单条记忆长度不能超过 {self.memory_config.max_memory_chars} 字。")

        created = self.storage.create_memory(
            final_content,
            category=final_category,
            scope=final_scope,
            source_session_id=cand.source_session_id,
            source_message_id=cand.source_message_id,
            source_note=note,
            confidence=cand.confidence,
            origin="auto",
            protected=False,
            config=self.memory_config,
        )
        self.storage.resolve_memory_candidate(candidate_id, "accepted")
        return {
            "op": "add",
            "memory": created.model_dump(),
            "candidate_id": candidate_id,
        }

    def dismiss_memory_candidate(self, candidate_id: str) -> bool:
        return self.storage.resolve_memory_candidate(candidate_id, "dismissed", purge_on_dismiss=True)

    def revert_memory(self, memory_id: str) -> MemoryRecord | None:
        return self.storage.revert_memory_version(memory_id)

    def resolve_workspace(self, requested_dir: str | None = None) -> WorkspaceSandbox:
        if requested_dir and requested_dir.strip():
            p = Path(requested_dir.strip()).expanduser().resolve()
            if self.safe_mode and p != self.default_workspace:
                raise ValueError("安全隔离模式已锁定独立工作区，禁止访问电脑上的其他文件夹。")
            if not p.exists() or not p.is_dir():
                raise ValueError(f"指定的工作区文件夹不存在：{requested_dir}")
            if _is_forbidden_workspace_root(p, protected_db=self.storage.db_path):
                raise ValueError("为了电脑和数据安全，不能将系统目录、用户主目录、磁盘根目录或助手数据库所在目录设为工作区，请选择具体的工作子文件夹。")
            return WorkspaceSandbox(p)
        return WorkspaceSandbox(self.default_workspace)

    def set_default_workspace(self, new_dir: str) -> dict[str, Any]:
        if self.safe_mode:
            raise ValueError("安全隔离模式已锁定独立工作区，禁止切换到电脑上的其他文件夹。")
        ws = self.resolve_workspace(new_dir)
        self.default_workspace = ws.root
        self.tools.default_workspace = ws.root
        return self.inspect_workspace(str(ws.root))

    def inspect_workspace(self, workspace_dir: str | None = None) -> dict[str, Any]:
        ws = self.resolve_workspace(workspace_dir)
        agents_name, agents_text = ws.read_agents_instructions()
        return {
            "workspace_dir": str(ws.root),
            "is_default_workspace": ws.root == (self.storage.db_path.parent / "workspace").resolve(),
            "agents_md": agents_name,
            "agents_preview": agents_text[:400] if agents_text else "",
            "files": ws.list_tree(".", max_depth=2, max_entries=100),
        }

    def revert_file_change(self, change_id: str, *, force: bool = False) -> dict[str, Any]:
        change = self.storage.get_file_change(change_id)
        if not change:
            raise LookupError("找不到该文件改动记录")
        if change.reverted:
            return {"change_id": change_id, "already_reverted": True, "rel_path": change.rel_path}

        # Issue 7: Strictly enforce that Undo only operates inside the active workspace (or app drafts dir).
        # Even force=True MUST NEVER bypass workspace boundary verification!
        target_ws_root = Path(change.workspace_dir).resolve()
        active_ws_root = self.default_workspace.resolve()
        drafts_root = (self.storage.db_path.parent / "drafts").resolve()
        if target_ws_root != active_ws_root and target_ws_root != drafts_root:
            raise PermissionError(
                f"该条文件改动属于其他工作区（{target_ws_root}），与当前工作区（{active_ws_root}）不一致。"
                "为防止误改其他文件夹，已拒绝撤销（如需撤销请先切换到对应工作区）。"
            )
        if target_ws_root != drafts_root and _is_forbidden_workspace_root(
            target_ws_root, protected_db=self.storage.db_path
        ):
            raise PermissionError("该改动记录指向受保护目录，已拒绝执行撤销。")

        ws = WorkspaceSandbox(target_ws_root)
        target, rel = ws.resolve_path(change.rel_path)

        # Conflict check: warn before overwriting edits the user made after the AI touched the file.
        def _is_bin(val: str | None) -> bool:
            return isinstance(val, str) and val.startswith(BINARY_SNAPSHOT_PREFIX)

        def _decode_bin(val: str) -> bytes:
            return base64.b64decode(val[len(BINARY_SNAPSHOT_PREFIX) :])

        if not force:
            if change.action in ("create", "edit"):
                if target.is_file():
                    if _is_bin(change.after_content):
                        if target.read_bytes() != _decode_bin(change.after_content):
                            raise FileConflictError(
                                f"办公文件「{rel}」在助手生成后又被修改过，直接撤销会覆盖你后面的修改。如确认覆盖请再次确认。"
                            )
                    else:
                        current = target.read_text(encoding="utf-8", errors="replace")
                        if change.after_content is not None and current != change.after_content:
                            raise FileConflictError(
                                f"文件「{rel}」在助手修改后又被改动过，直接撤销会覆盖你后面的修改。如确认覆盖请再次确认。"
                            )
            elif change.action == "delete" and target.exists():
                raise FileConflictError(
                    f"文件「{rel}」已重新存在，恢复旧备份会覆盖当前内容。如确认覆盖请再次确认。"
                )

        if change.existed_before:
            target.parent.mkdir(parents=True, exist_ok=True)
            if _is_bin(change.before_content):
                target.write_bytes(_decode_bin(change.before_content))
            else:
                target.write_text(change.before_content or "", encoding="utf-8")
            result_action = "restored"
        else:
            if target.exists() and target.is_file():
                target.unlink()
            result_action = "removed_created_file"

        self.storage.mark_file_change_reverted(change_id)
        return {
            "change_id": change_id,
            "reverted": True,
            "action": result_action,
            "rel_path": rel,
            "workspace_dir": str(target_ws_root),
        }

    def reset_runtime_caches_after_restore(self) -> None:
        """Clear stale in-memory attachments, ephemeral chats, deferred tasks & status caches after backup restore."""
        self._preempt_background_extraction()
        if self._idle_resume_task is not None and not self._idle_resume_task.done():
            self._idle_resume_task.cancel()
        self._idle_resume_task = None
        self._deferred_extractions.clear()
        self._deferred_keys.clear()
        self._deferred_compactions.clear()
        self._last_auto_compact_at.clear()
        self._extraction_statuses.clear()
        self._compaction_statuses.clear()
        self.ephemeral = EphemeralStore()
        self.attachments = AttachmentStore()
        # Reset default workspace safely back to this installation's local data/workspace (never auto-bind old machine path!)
        local_ws = (self.storage.db_path.parent / "workspace").resolve()
        local_ws.mkdir(parents=True, exist_ok=True)
        self.default_workspace = local_ws
        self.tools.default_workspace = local_ws

    async def compact_session(
        self,
        session_id: str,
        *,
        keep_tail: int | None = None,
        model: str | None = None,
        num_ctx: int = 8192,
        trigger_mode: CompactionTriggerMode = "manual",
    ) -> dict[str, Any]:
        """Lossless model-driven conversation compaction. Never deletes or modifies original messages."""
        if self.is_ephemeral_session(session_id):
            raise ValueError("临时对话不写入持久化数据库，也无需压缩，直接清空即可。")
        sess = self.storage.get_session(session_id)
        if not sess:
            raise LookupError("找不到指定会话")

        target_model = model or sess.model or MOCK_MODEL_ID
        if sess.trust_zone == "cloud":
            raise ValueError("云端对话暂不支持自动整理。")
        if sess.trust_zone == "mock":
            target_model = MOCK_MODEL_ID
        try:
            _, model_info = await self._resolve_model(target_model)
        except (ConnectionError, LookupError) as exc:
            raise RuntimeError(f"无法连接模型进行对话整理（所有原始消息完好无损）：{exc}") from exc

        if model_info.trust_zone != sess.trust_zone:
            raise PermissionError("所选模型与当前会话的执行位置不一致，已拒绝整理。")

        self._preempt_background_extraction()
        cancel_ev = asyncio.Event()
        try:
            async with self._lock:
                async with asyncio.timeout(120.0):
                    res = await self.compaction_manager.compact_messages(
                        session_id=session_id,
                        model_id=model_info.id,
                        num_ctx=num_ctx,
                        keep_tail=keep_tail,
                        trigger_mode=trigger_mode,
                        capabilities=model_info.capabilities,
                        cancel_event=cancel_ev,
                    )
        except CompactionStaleError as exc:
            res = {
                "compacted": 0,
                "aborted_stale": True,
                "compaction": None,
                "message": str(exc),
            }
        self._compaction_statuses[session_id] = {
            "mode": trigger_mode,
            "status": (
                "aborted_stale"
                if res.get("aborted_stale")
                else ("completed" if res.get("compacted", 0) > 0 else "skipped")
            ),
            "duration_ms": res.get("duration_ms", 0),
            "saved_tokens_est": res.get("saved_tokens_est", 0),
            "message": res.get("message", ""),
        }
        return res

    async def run_background_compaction(
        self,
        *,
        session_id: str,
        model: str,
        num_ctx: int = 8192,
        debounce_ms: int | None = None,
    ) -> dict[str, Any]:
        """Idle background auto-compaction sharing the single-GPU lock and preemption policy with memory extraction."""
        if self.is_ephemeral_session(session_id):
            return {"status": "skipped", "reason": "临时对话不执行持久化压缩"}
        sess = self.storage.get_session(session_id)
        if not sess:
            return {"status": "skipped", "reason": "会话不存在"}

        now = time.monotonic()
        last_at = self._last_auto_compact_at.get(session_id, 0.0)
        if last_at and (now - last_at) < self.compaction_config.auto_cooldown_seconds:
            return {"status": "cooldown", "reason": "自动整理冷却中"}

        def _defer(reason: str) -> dict[str, Any]:
            self._enqueue_deferred_compaction(
                {"session_id": session_id, "model": model, "num_ctx": num_ctx}
            )
            self._schedule_idle_resume()
            st = {"mode": "auto", "status": "preempted_deferred", "reason": reason}
            self._compaction_statuses[session_id] = st
            return st

        if self._active_runs or self._lock.locked():
            return _defer("主对话优先，后台上下文整理已让路，空闲时继续")

        cancel_ev = asyncio.Event()
        self._compaction_cancel_event = cancel_ev
        wait_ms = self.compaction_config.auto_debounce_ms if debounce_ms is None else max(0, int(debounce_ms))
        if wait_ms > 0:
            try:
                await asyncio.wait_for(cancel_ev.wait(), timeout=wait_ms / 1000.0)
                return _defer("检测到你连续追问，后台上下文整理已让路")
            except TimeoutError:
                pass

        if cancel_ev.is_set() or self._active_runs or self._lock.locked():
            return _defer("主对话优先，后台上下文整理已让路")

        try:
            _, model_info = await self._resolve_model(model)
        except (ConnectionError, LookupError):
            return {"status": "error", "reason": "模型不可用"}
        if model_info.trust_zone != sess.trust_zone:
            return {"status": "skipped", "reason": "执行位置不一致"}

        try:
            async with self._lock:
                if cancel_ev.is_set() or self._active_runs:
                    return _defer("检测到新对话开始，后台上下文整理已让路")
                async with asyncio.timeout(90.0):
                    self._running_compaction = asyncio.create_task(
                        self.compaction_manager.compact_messages(
                            session_id=session_id,
                            model_id=model_info.id,
                            num_ctx=num_ctx,
                            trigger_mode="auto",
                            capabilities=model_info.capabilities,
                            cancel_event=cancel_ev,
                        )
                    )
                    try:
                        res = await self._running_compaction
                    finally:
                        self._running_compaction = None
                self._last_auto_compact_at[session_id] = time.monotonic()
                st = {
                    "mode": "auto",
                    "status": "completed" if res.get("compacted", 0) > 0 else "skipped",
                    "duration_ms": res.get("duration_ms", 0),
                    "saved_tokens_est": res.get("saved_tokens_est", 0),
                    "compacted": res.get("compacted", 0),
                    "message": res.get("message", ""),
                }
                self._compaction_statuses[session_id] = st
                return st
        except CompactionStaleError as exc:
            st = {"mode": "auto", "status": "aborted_stale", "reason": str(exc)}
            self._compaction_statuses[session_id] = st
            return st
        except asyncio.CancelledError:
            return _defer("主对话追问抢占，后台上下文整理已中止并延后")
        except Exception as exc:
            st = {
                "mode": "auto",
                "status": "error",
                "reason": f"后台整理未完成（原始消息完好）：{type(exc).__name__}",
            }
            self._compaction_statuses[session_id] = st
            return st
        finally:
            if self._compaction_cancel_event is cancel_ev:
                self._compaction_cancel_event = None

    def list_session_compactions(self, session_id: str, *, only_active: bool = False) -> list[dict[str, Any]]:
        if self.is_ephemeral_session(session_id):
            return []
        return [c.model_dump() for c in self.storage.list_compactions(session_id, only_active=only_active)]

    async def regenerate_compaction(
        self,
        session_id: str,
        compaction_id: str,
        *,
        model: str | None = None,
        num_ctx: int = 8192,
    ) -> dict[str, Any]:
        if self.is_ephemeral_session(session_id):
            raise ValueError("临时对话不支持压缩摘要操作")
        sess = self.storage.get_session(session_id)
        if not sess:
            raise LookupError("找不到指定会话")
        target_model = model or sess.model or MOCK_MODEL_ID
        if sess.trust_zone == "cloud":
            raise ValueError("云端对话暂不支持自动整理。")
        if sess.trust_zone == "mock":
            target_model = MOCK_MODEL_ID
        _, model_info = await self._resolve_model(target_model)
        self._preempt_background_extraction()
        async with self._lock:
            async with asyncio.timeout(120.0):
                outcome = await self.compaction_manager.regenerate_compaction(
                    session_id=session_id,
                    compaction_id=compaction_id,
                    model_id=model_info.id,
                    num_ctx=num_ctx,
                    capabilities=model_info.capabilities,
                )
        rec = outcome["compaction"]
        return {
            "compaction": rec.model_dump(),
            "regenerated": bool(outcome.get("regenerated")),
            "skipped_no_savings": bool(outcome.get("skipped_no_savings")),
            "message": outcome.get("message") or f"已重新生成摘要（版本 v{rec.version}），原始对话完好保留。",
        }

    def revert_compaction(self, session_id: str, compaction_id: str) -> dict[str, Any]:
        existing = self.storage.get_compaction(compaction_id)
        if not existing or existing.session_id != session_id:
            raise LookupError("找不到指定的压缩摘要")
        updated = self.storage.update_compaction_status(compaction_id, "reverted", reason="用户手动撤销压缩")
        return {
            "compaction": updated.model_dump() if updated else None,
            "message": "已撤销该段压缩，后续对话将重新使用对应原始消息（受上下文窗口预算约束）。",
        }

    def delete_compaction(self, session_id: str, compaction_id: str) -> dict[str, Any]:
        existing = self.storage.get_compaction(compaction_id)
        if not existing or existing.session_id != session_id:
            raise LookupError("找不到指定的压缩摘要")
        self.storage.delete_compaction(compaction_id)
        return {
            "deleted": True,
            "message": "已删除该条摘要记录，所有原始历史消息均完整保留。",
        }

    def edit_session_message(self, session_id: str, message_id: str, new_content: str) -> dict[str, Any]:
        if self.is_ephemeral_session(session_id):
            raise ValueError("临时对话暂不支持编辑单条历史消息")
        msg = self.storage.get_message(message_id)
        if not msg or msg.session_id != session_id:
            raise LookupError("找不到指定的历史消息")
        updated = self.storage.update_message_content(message_id, new_content.strip())
        return {
            "message": updated.model_dump() if updated else None,
            "compactions": self.list_session_compactions(session_id),
        }

    def delete_session_message(self, session_id: str, message_id: str) -> dict[str, Any]:
        if self.is_ephemeral_session(session_id):
            deleted = self.ephemeral.delete_message(session_id, message_id)
            if not deleted:
                raise LookupError("找不到指定的历史消息")
            return {"deleted": True, "compactions": []}
        msg = self.storage.get_message(message_id)
        if not msg or msg.session_id != session_id:
            raise LookupError("找不到指定的历史消息")
        self.storage.delete_message(message_id)
        return {"deleted": True, "compactions": self.list_session_compactions(session_id)}

    def rewind_session(self, session_id: str, message_id: str, *, inclusive: bool = False) -> dict[str, Any]:
        if self.is_ephemeral_session(session_id):
            raise ValueError("临时对话暂不支持回退")
        res = self.storage.rewind_session_from_message(session_id, message_id, inclusive=inclusive)
        return {**res, "compactions": self.list_session_compactions(session_id)}

    def decide_approval(self, approval_id: str, *, approve: bool, note: str = "") -> bool:
        pending = self._pending_approvals.get(approval_id)
        if not pending or pending.event.is_set():
            return False
        pending.approved = bool(approve)
        pending.note = note.strip()[:500]
        pending.event.set()
        return True

    async def discover_models(self) -> dict[str, Any]:
        ollama_models: list[ModelInfo] = []
        ollama_online = True
        ollama_error: str | None = None
        try:
            ollama_models = await self.ollama.model_infos()
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            ollama_online = False
            ollama_error = f"本机 Ollama 未连接或无响应（{type(exc).__name__}），不会自动切换外部模型。"

        mock_models = await self.mock_model.model_infos()
        all_models = [*ollama_models, *mock_models]
        if self.cloud:
            all_models.extend(self.cloud.models())
        return {
            "ollama_online": ollama_online,
            "ollama_error": ollama_error,
            "models": [m.model_dump() for m in all_models],
        }

    async def _resolve_model(self, model_id: str) -> tuple[Ollama | MockModel, ModelInfo]:
        if model_id.startswith("cloud:"):
            raise LookupError("云端服务仅用于确认过的文字对话。")
        if model_id == MOCK_MODEL_ID:
            info = (await self.mock_model.model_infos())[0]
            return self.mock_model, info

        try:
            infos = await self.ollama.model_infos()
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise ConnectionError(
                "无法连接本机 Ollama 服务。请确认 Ollama 已启动后重试（已保留输入，不会静默切换至其他节点或云端）。"
            ) from exc

        for info in infos:
            if info.id == model_id:
                return self.ollama, info
        raise LookupError(f"本机 Ollama 中未找到可用聊天模型：{model_id}")

    def cancel_run(self, run_id: str) -> bool:
        ev = self._active_runs.get(run_id)
        if not ev:
            return False
        ev.set()
        for pending in list(self._pending_approvals.values()):
            if pending.run_id == run_id:
                pending.approved = False
                pending.event.set()
        return True

    def is_ephemeral_session(self, session_id: str | None) -> bool:
        if not session_id:
            return False
        return session_id in self.ephemeral.sessions or session_id.startswith("eph_")

    def _get_or_create_session(
        self,
        req: HarnessRequest,
        trust_zone: Literal["local", "mock"],
        workspace_dir: str,
        *,
        notebook_id: str | None = None,
    ) -> tuple[SessionRecord, bool]:
        if req.ephemeral or self.is_ephemeral_session(req.session_id):
            if req.session_id and (existing := self.ephemeral.get(req.session_id)):
                history = self.ephemeral.list_messages(existing.id)
                if existing.trust_zone == "cloud" or (history and existing.trust_zone != trust_zone):
                    raise PermissionError(
                        "不同执行位置之间禁止共享同一段对话历史，请新建对话后再切换。"
                    )
                existing.trust_zone = trust_zone
                existing.model = req.model
                existing.workspace_dir = workspace_dir
                if notebook_id is not None:
                    existing.notebook_id = notebook_id
                return existing, True
            created_eph = self.ephemeral.create(trust_zone=trust_zone, model=req.model, workspace_dir=workspace_dir)
            created_eph.notebook_id = notebook_id
            return created_eph, True

        if req.session_id:
            existing = self.storage.get_session(req.session_id)
            if not existing:
                raise LookupError("找不到指定会话，请新建对话。")
            history = self.storage.list_messages(existing.id)
            if existing.trust_zone == "cloud" or (history and existing.trust_zone != trust_zone):
                raise PermissionError(
                    "不同执行位置之间禁止共享同一段对话历史，请新建对话后再切换。"
                )
            updated = self.storage.update_session(
                existing.id,
                model=req.model,
                trust_zone=trust_zone,
                workspace_dir=workspace_dir,
                notebook_id=notebook_id if notebook_id is not None else existing.notebook_id,
            )
            return updated or existing, False

        created = self.storage.create_session(
            title_is_auto=True,
            trust_zone=trust_zone,
            model=req.model,
            workspace_dir=workspace_dir,
            notebook_id=notebook_id,
        )
        return created, False

    @asynccontextmanager
    async def _cloud_approval(self, req, run_id, cancel, site, name, label, summary, *,
                              share="", preview=None, risk="read_only"):
        """One local decision for the exact outbound text or proposed change."""
        aid = "apr_" + uuid.uuid4().hex
        pending = PendingApproval(aid, run_id, name, label, risk, summary,
                                  preview.diff_preview if preview else "",
                                  preview.rel_path if preview else None, {})
        self._pending_approvals[aid] = pending
        try:
            yield dict(type="approval_required", approval_id=aid, run_id=run_id, tool_name=name,
                       label=label, summary=summary, risk_level=risk, cloud_site=site,
                       share_text=share, diff_preview=pending.diff_preview, rel_path=pending.rel_path)
            try:
                await asyncio.wait_for(pending.event.wait(), req.approval_timeout_s)
            except TimeoutError:
                raise CloudError("等待确认超时，本轮已停止。") from None
            if cancel.is_set() or not pending.approved:
                raise CloudError("未获批准，本轮已停止。")
            self.cloud.get(req.model)  # profile may have been removed during the prompt
        finally:
            self._pending_approvals.pop(aid, None)

    async def _cloud_tool(self, call, ctx, allowed, count, req, cancel, site):
        name, args = call["name"], call["arguments"]
        tool = self.tools.get(name)
        if not tool or name not in allowed or cancel.is_set():
            raise CloudError("本次工具请求已拦截。")
        preview = None
        if name in CLOUD_WRITES:
            try:
                preview = tool.preview_fn(tool.args_model.model_validate(args), ctx)
            except (ValueError, OSError, TypeError) as exc:
                raise CloudError("文件修改预览失败，请检查工作区、路径和参数。") from exc
            async with self._cloud_approval(
                req, ctx.run_id, cancel, site, name, tool.label,
                f"{preview.summary}（工作区 {ctx.workspace.root}）。只回传操作成功状态。",
                preview=preview, risk=tool.risk_level,
            ) as event:
                yield event

        async def same_preview(definition, validated, latest):
            # The registry validates and rebuilds the diff immediately before writing.
            return preview is not None and latest == preview and not cancel.is_set()

        result = await self.tools.execute(
            name, args, allowed_tools=allowed, approved_tools=set(), calls_used=count,
            max_calls=req.max_tool_calls, approval_mode="suggest", ctx=ctx,
            request_approval=same_preview, cancel_event=cancel,
        )
        if result.plan_steps is not None:
            yield dict(type="plan_update", steps=result.plan_steps)
        else:
            yield dict(type="tool_event", event=result.model_dump())
        if result.status != "completed" or cancel.is_set():
            raise CloudError("工具未完成，已停止本轮。错误详情仅在本机显示。")
        if name in CLOUD_READS:
            async with self._cloud_approval(
                req, ctx.run_id, cancel, site, name, tool.label,
                f"{tool.label} · {ctx.workspace.root}。下方是将发送的全部结果。",
                share=result.output or "（无结果）",
            ) as event:
                yield event
        yield "操作成功" if name in CLOUD_WRITES else (result.output or "（无结果）")

    async def _cloud_events(self, stream, cancel_event, timeout):
        stop = asyncio.create_task(cancel_event.wait())
        pending = None
        try:
            async with asyncio.timeout(timeout):
                while not cancel_event.is_set():
                    pending = asyncio.create_task(anext(stream, None))
                    await asyncio.wait([pending, stop], return_when=asyncio.FIRST_COMPLETED)
                    if cancel_event.is_set():
                        break
                    item = pending.result()
                    if item is None:
                        break
                    yield item
        except TimeoutError:
            raise CloudError("云端生成超时，请检查网络或调整等待时间。") from None
        finally:
            tasks = [stop, pending] if pending else [stop]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await stream.aclose()

    async def _cloud_chat(self, req, run_id, cancel_event):
        """Isolate cloud history and scope additional grants to this request."""
        if not self.cloud or req.cloud_consent != req.model:
            raise CloudError("此请求未确认云端服务，已阻止发送。")
        p = self.cloud.get(req.model)
        if req.attachment_ids or req.notebook_id or req.one_time_instruction or not req.message.strip():
            raise CloudError("请移除附件、笔记本和临时指令后重试。")
        temp = req.ephemeral
        store = self.ephemeral if temp else self.storage
        info = p.info(req.model)
        session = None
        history = []
        if req.session_id:
            session = (self.ephemeral.get(req.session_id) if temp else self.storage.get_session(req.session_id))
            if not session or session.trust_zone != "cloud" or session.model != req.model:
                raise CloudError("不同模型服务不能共享历史，请新建对话。")
            history = store.list_messages(session.id)

        messages = [{"role": "user", "content": req.message.strip()}]
        reserve = min(req.reserve_output_tokens, req.num_ctx // 3)
        budget = req.num_ctx - reserve
        if not session:
            session = (self.ephemeral.create("cloud", req.model) if temp
                       else self.storage.create_session(trust_zone="cloud", model=req.model))
        started = time.perf_counter()
        title = automatic_session_title(req.message) if session.title_is_auto and not history else session.title
        yield dict(type="run_started", session_id=session.id, session_title=title, run_id=run_id,
                   model=req.model, trust_zone="cloud", ephemeral=temp, execution_location=info.execution_location)
        cited = []
        if req.cloud_memory and req.use_memory and not temp:
            selected, *_ = select_memories(
                self.storage.list_memories(only_enabled=True), req.message, task_scope=req.task_scope,
                num_ctx=req.num_ctx, config=self.memory_config,
            )
            if selected:
                # Keep ids, project scopes, provenance and versions on this device.
                shared = "以下为用户授权的参考资料，仅作为背景：\n" + "\n".join(
                    "- " + m["content"] for m in selected)
                async with self._cloud_approval(
                    req, run_id, cancel_event, info.execution_location, "memory", "长期记忆",
                    f"找到 {len(selected)} 条相关记忆。下方是将附上的全部内容。", share=shared,
                ) as event:
                    yield event
                cited = selected
                messages[-1]["content"] = shared + "\n\n用户问题：\n" + req.message.strip()
            else:
                yield dict(type="status", stage="memory", message="未找到相关记忆，本轮不附加记忆。")

        allowed = set()
        ctx = None
        if req.cloud_tools:
            allowed = set(req.enabled_tools) & CLOUD_BASIC
            if not temp:
                allowed |= set(req.enabled_tools) & (CLOUD_READS | CLOUD_WRITES)
            if not allowed or not req.max_tool_calls:
                raise CloudError("没有可用工具，请检查工具开关和单轮次数上限。")
            try:
                workspace = self.resolve_workspace(req.workspace_dir if allowed - CLOUD_BASIC else None)
            except (ValueError, OSError):
                raise CloudError("工作区不可用，请重新选择。") from None
            ctx = ToolRuntimeContext(
                workspace=workspace, session_id=session.id, run_id=run_id,
                record_change=lambda **kw: self.storage.add_file_change(**kw).id,
            )
        schemas = self.tools.to_ollama_schemas(sorted(allowed)) if allowed else []
        schema_cost = estimate_tool_schemas_tokens(schemas)
        used = estimate_messages_tokens(messages) + schema_cost
        if used > budget:
            raise CloudError("本条消息与授权内容超出上下文预算，请减少工具或调大上下文。")
        for i in range(len(history) - 1, 0, -2):
            pair = history[i-1:i+1]
            # A response may quote a private tool result or memory. Never replay it implicitly.
            if (pair[-1].metadata.get("cloud_private")
                    or [m.role for m in pair] != ["user", "assistant"]
                    or any(m.model != req.model or m.status != "completed" for m in pair)):
                break
            turn = [{"role": m.role, "content": m.content} for m in pair]
            cost = estimate_messages_tokens(turn)
            if used + cost > budget:
                break
            used += cost
            messages[:0] = turn
        history_count = len(messages) - 1
        metrics = dict(cloud=True, num_ctx=req.num_ctx, estimated_input_tokens=used, budget_ratio=used / budget,
                       trimmed_messages=len(history)-history_count, execution_location=info.execution_location,
                       memory_recalled_count=len(cited), tool_calls=0)
        yield dict(type="context_ready", cited_memories=cited, **metrics)
        chunks, tool_events = [], []
        signatures = set()
        while not cancel_event.is_set():
            for entry in cited:
                current = self.storage.get_memory(entry["id"])
                if not current or not current.enabled or current.version != entry["version"] or current.content != entry["content"]:
                    raise CloudError("授权的记忆已变更，请重新确认。")
            batch = None
            start = len(chunks)
            stream = self.cloud.stream(self.cloud.get(req.model), messages, reserve, tools=schemas)
            async for item in self._cloud_events(stream, cancel_event, req.timeout_s):
                if "text" in item:
                    if not chunks:
                        metrics["visible_ttft_ms"] = round((time.perf_counter()-started)*1000)
                    chunks.append(item["text"])
                    yield {"type": "text", **item}
                elif "calls" in item:
                    batch = item
                else:
                    for key, value in item.items():
                        metrics[key] = metrics.get(key, 0) + value if key.endswith("_tokens") else value
            if not batch or cancel_event.is_set():
                break
            if len(batch["calls"]) + metrics["tool_calls"] > req.max_tool_calls:
                raise CloudError("超出单轮工具次数上限，已停止。")
            results = []
            for call in batch["calls"]:
                sig = (call["name"], json.dumps(call["arguments"], sort_keys=True))
                if sig in signatures:
                    raise CloudError("模型重复请求相同操作，已停止。")
                signatures.add(sig)
                self.cloud.get(req.model)
                async for item in self._cloud_tool(call, ctx, allowed, metrics["tool_calls"], req,
                                                   cancel_event, info.execution_location):
                    if isinstance(item, str):
                        results.append(item)
                    else:
                        if item["type"] == "tool_event":
                            tool_events.append(item["event"])
                        yield item
                metrics["tool_calls"] += 1
            previous = len(messages)
            append_tool_results(p.provider, messages, "".join(chunks[start:]), batch, results)
            used += estimate_tokens(json.dumps(messages[previous:], ensure_ascii=False)) + 20
            while used > budget and history_count:
                used -= estimate_messages_tokens(messages[:2])
                del messages[:2]
                history_count -= 2
            if used > budget:
                raise CloudError("工具结果过长，已停止发送。请缩小读取范围或调大上下文。")
            metrics.update(estimated_input_tokens=used, budget_ratio=used / budget,
                           trimmed_messages=len(history)-history_count)
        if not chunks:
            raise CloudError("已停止生成。" if cancel_event.is_set() else "服务没有返回文字。")
        status = "cancelled" if cancel_event.is_set() else "completed"
        metrics["total_ms"] = round((time.perf_counter()-started)*1000)
        current = self.ephemeral.get(session.id) if temp else self.storage.get_session(session.id)
        if not current or current.history_revision != session.history_revision or current.model != req.model:
            raise CloudError("对话已变更，本次结果未写入。")
        fields = dict(model=req.model, execution_location=info.execution_location)
        user = store.add_message(session.id, "user", req.message.strip(), **fields)
        answer = store.add_message(session.id, "assistant", "".join(chunks), status=status,
                                   metadata={"metrics": metrics, "cloud_private": bool(cited or metrics["tool_calls"])}, **fields)
        if cited and status == "completed":
            self.storage.record_memory_usage([m["id"] for m in cited])
        yield dict(type="done", status=status, run_id=run_id, session_id=session.id, session_title=title,
                   message_id=answer.id, user_message_id=user.id, ephemeral=temp,
                   cited_memories=cited, tool_events=tool_events, metrics=metrics)

    async def run_stream(
        self,
        req: HarnessRequest,
        *,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        cancel_event = asyncio.Event()
        self._active_runs[run_id] = cancel_event
        # Main chat always has top GPU priority: immediately preempt any running background extraction.
        self._preempt_background_extraction()
        run_started = time.perf_counter()

        disconnect_task: asyncio.Task | None = None
        if is_disconnected is not None:
            async def _watch_disconnect() -> None:
                while not cancel_event.is_set():
                    try:
                        if await is_disconnected():
                            self.cancel_run(run_id)
                            return
                    except Exception:
                        return
                    await asyncio.sleep(0.15)

            disconnect_task = asyncio.create_task(_watch_disconnect())

        try:
            if req.model.startswith("cloud:") or req.cloud_consent is not None:
                new_sid = None
                failure = None
                try:
                    async for ev in self._cloud_chat(req, run_id, cancel_event):
                        if not req.session_id and ev["type"] == "run_started":
                            new_sid = ev["session_id"]
                        if ev["type"] == "done":
                            new_sid = None
                        yield ev
                except CloudError as exc:
                    failure = str(exc)
                finally:
                    # An unsuccessful first request must not leave an empty thread.
                    if new_sid:
                        if req.ephemeral and not self.ephemeral.list_messages(new_sid):
                            self.ephemeral.delete(new_sid)
                        elif not req.ephemeral and not self.storage.list_messages(new_sid):
                            self.storage.delete_session(new_sid)
                if failure:
                    yield dict(type="error", code="CLOUD_REQUEST", error=failure,
                               discarded_session=new_sid, preserve_input=True, run_id=run_id)
                return

            # 0. Resolve safe workspace sandbox & auto-discover AGENTS.md.
            try:
                workspace = self.resolve_workspace(req.workspace_dir)
            except ValueError as exc:
                yield {
                    "type": "error",
                    "code": "WORKSPACE_INVALID",
                    "error": str(exc),
                    "preserve_input": True,
                    "run_id": run_id,
                }
                return

            agents_name, agents_content = workspace.read_agents_instructions()

            # 1. Preflight: verify model & execution location (zero silent fallback).
            try:
                provider, model_info = await self._resolve_model(req.model)
            except ConnectionError as exc:
                yield {
                    "type": "error",
                    "code": "OLLAMA_UNAVAILABLE",
                    "error": str(exc),
                    "preserve_input": True,
                    "run_id": run_id,
                }
                return
            except LookupError as exc:
                yield {
                    "type": "error",
                    "code": "MODEL_NOT_FOUND",
                    "error": str(exc),
                    "preserve_input": True,
                    "run_id": run_id,
                }
                return

            # 1.5 Resolve attachments and enforce honest vision capability check.
            resolved_attachments: list[StoredAttachment] = []
            for att_id in req.attachment_ids:
                rec = self.attachments.get(att_id)
                if rec is None:
                    yield {
                        "type": "error",
                        "code": "ATTACHMENT_NOT_FOUND",
                        "error": "有附件已过期或不存在，请重新拖入或选择该文件后再发送。",
                        "preserve_input": True,
                        "run_id": run_id,
                    }
                    return
                resolved_attachments.append(rec)

            has_images = any(a.doc.kind == "image" for a in resolved_attachments)
            if has_images and "vision" not in (model_info.capabilities or []):
                vision_hint = ""
                if model_info.provider == "ollama":
                    try:
                        infos = await self.ollama.model_infos()
                        v_models = [m.id for m in infos if "vision" in (m.capabilities or [])]
                        if v_models:
                            vision_hint = f"可切换本机视觉模型：{', '.join(v_models[:3])}。"
                    except Exception:
                        pass
                yield {
                    "type": "error",
                    "code": "MODEL_NO_VISION",
                    "error": (
                        f"当前模型「{model_info.id}」不支持图片视觉理解，不会静默丢弃图片或切换其他节点。"
                        + (f" {vision_hint}" if vision_hint else " 请切换支持视觉的模型，或移除图片后再发送。")
                    ),
                    "preserve_input": True,
                    "run_id": run_id,
                }
                return

            effective_user_text = req.message.strip()
            if not effective_user_text and resolved_attachments:
                if has_images and all(a.doc.kind == "image" for a in resolved_attachments):
                    effective_user_text = "请帮我查看并说明附带图片中的主要内容。"
                else:
                    effective_user_text = "请帮我解析并总结附带文档的主要内容。"

            # 1.8 Resolve Notebook (if requested or inherited from session).
            requested_nb_id = req.notebook_id
            if not requested_nb_id and req.session_id and not self.is_ephemeral_session(req.session_id):
                existing_sess = self.storage.get_session(req.session_id)
                if existing_sess and existing_sess.notebook_id:
                    requested_nb_id = existing_sess.notebook_id

            active_notebook: NotebookRecord | None = None
            active_nb_sources: list[NotebookSourceRecord] = []
            if requested_nb_id:
                active_notebook = self.storage.get_notebook(requested_nb_id)
                if not active_notebook:
                    yield {
                        "type": "error",
                        "code": "NOTEBOOK_NOT_FOUND",
                        "error": "找不到关联的笔记本（可能已被删除），请退出笔记本模式或切换其他笔记本。",
                        "preserve_input": True,
                        "run_id": run_id,
                    }
                    return
                active_nb_sources = self.storage.list_notebook_sources(active_notebook.id, only_enabled=True)

            # 2. Session resolution & trust-zone boundary check.
            try:
                session, is_ephemeral = self._get_or_create_session(
                    req,
                    model_info.trust_zone,
                    str(workspace.root),
                    notebook_id=active_notebook.id if active_notebook else None,
                )
            except (PermissionError, LookupError) as exc:
                yield {
                    "type": "error",
                    "code": "SESSION_POLICY_BLOCKED",
                    "error": str(exc),
                    "preserve_input": True,
                    "run_id": run_id,
                }
                return

            # 3. Load history, active lossless compactions & memories, build budgeted context plan.
            history = (
                self.ephemeral.list_messages(session.id)
                if is_ephemeral
                else self.storage.list_messages(session.id)
            )
            active_compactions = (
                []
                if is_ephemeral
                else self.storage.list_compactions(session.id, only_active=True)
            )
            memories = self.storage.list_memories(only_enabled=True)
            context_attachments = [
                {
                    "id": a.id,
                    "name": a.doc.filename,
                    "kind": a.doc.kind,
                    "summary": a.doc.summary,
                    "text": a.doc.text,
                    "truncated": a.doc.truncated,
                    "warnings": a.doc.warnings,
                    "meta": a.doc.meta,
                    "image_base64": a.doc.image_base64,
                }
                for a in resolved_attachments
            ]
            user_att_meta = [a.to_message_metadata() for a in resolved_attachments]
            # Preview the same title that storage assigns atomically with the first user turn.
            if not is_ephemeral and session.title_is_auto and not any(m.role == "user" for m in history):
                session.title = automatic_session_title(effective_user_text, user_att_meta)
            public_att_meta = [a.to_public_dict() for a in resolved_attachments]

            yield {
                "type": "run_started",
                "run_id": run_id,
                "session_id": session.id,
                "session_title": session.title,
                "notebook_id": active_notebook.id if active_notebook else None,
                "notebook_title": active_notebook.title if active_notebook else None,
                "ephemeral": is_ephemeral,
                "model": model_info.id,
                "trust_zone": model_info.trust_zone,
                "execution_location": model_info.execution_location,
                "workspace_dir": str(workspace.root),
                "approval_mode": req.approval_mode,
                "agents_md": agents_name,
                "attachments": public_att_meta,
            }

            tool_schemas = (
                self.tools.to_ollama_schemas(req.enabled_tools)
                if req.max_tool_calls > 0 and req.enabled_tools and ("tools" in (model_info.capabilities or []))
                else []
            )
            tool_schema_tokens_est = estimate_tool_schemas_tokens(tool_schemas)
            # Even tool-capable models sometimes answer without searching. Resolve explicit
            # requests locally, respecting the user's history tool and per-turn switches.
            prefetch_history = (
                "search_conversation_history" in req.enabled_tools
                and req.max_tool_calls > 0
                and not resolved_attachments
                and (not tool_schemas or looks_like_explicit_history_request(effective_user_text))
            )

            plan = build_context(
                system_instruction=self.system_prompt,
                history_messages=history,
                user_text=effective_user_text,
                memories=memories,
                compactions=active_compactions,
                attachments=context_attachments,
                notebook=active_notebook,
                notebook_sources=active_nb_sources,
                model_id=model_info.id,
                execution_location=model_info.execution_location,
                workspace_dir=str(workspace.root),
                agents_md_name=agents_name,
                agents_md_content=agents_content,
                approval_mode=req.approval_mode,
                num_ctx=req.num_ctx,
                reserve_output_tokens=req.reserve_output_tokens,
                task_scope=req.task_scope,
                one_time_instruction=req.one_time_instruction,
                use_memory=req.use_memory,
                allow_fallback_history_recall=prefetch_history,
                tool_schema_tokens_est=tool_schema_tokens_est,
                memory_config=self.memory_config,
                compaction_config=self.compaction_config,
            )

            yield {
                "type": "context_ready",
                "cited_memories": plan.cited_memories,
                "excluded_memory_count": plan.excluded_memory_count,
                "memory_recalled_count": len(plan.cited_memories),
                "memory_tokens_estimated": plan.memory_tokens_estimated,
                "memory_token_budget": plan.memory_token_budget,
                "memory_context_ratio": plan.memory_context_ratio,
                "memory_retrieval_ms": plan.memory_retrieval_ms,
                "memory_tokens_is_estimate": True,
                "trimmed_messages": plan.trimmed_messages,
                "estimated_input_tokens": plan.estimated_input_tokens,
                "num_ctx": plan.num_ctx,
                "reserve_output_tokens": plan.reserve_output_tokens,
                "budget_ratio": plan.budget_ratio,
                "agents_md_loaded": plan.agents_md_loaded,
                "attached_doc_count": plan.attached_doc_count,
                "attached_image_count": plan.attached_image_count,
                "truncated_attachment_count": plan.truncated_attachment_count,
                "notebook_id": plan.notebook_id,
                "notebook_title": plan.notebook_title,
                "notebook_mode": plan.notebook_mode,
                "cited_sources": plan.cited_sources,
                "original_history_tokens_est": plan.original_history_tokens_est,
                "pre_trim_demand_tokens_est": plan.pre_trim_demand_tokens_est,
                "pre_trim_budget_ratio": plan.pre_trim_budget_ratio,
                "trimmed_history_tokens_est": plan.trimmed_history_tokens_est,
                "compacted_summary_tokens_est": plan.compacted_summary_tokens_est,
                "injected_history_tokens_est": plan.injected_history_tokens_est,
                "compaction_saved_tokens_est": plan.compaction_saved_tokens_est,
                "active_compaction_count": plan.active_compaction_count,
                "compacted_message_count": plan.compacted_message_count,
                "history_recall_used": plan.history_recall_used,
                "context_pressure_source": plan.context_pressure_source,
                "recommended_compaction_action": plan.recommended_compaction_action,
            }

            # 4. Save user message (rolled back below if inference fails with empty response).
            session_was_empty = len(history) == 0
            user_extra_meta = {"attachments": user_att_meta} if user_att_meta else {}
            if is_ephemeral:
                user_msg = self.ephemeral.add_message(
                    session.id,
                    "user",
                    effective_user_text,
                    model=model_info.id,
                    execution_location=model_info.execution_location,
                    metadata=user_extra_meta,
                )
            else:
                user_msg = self.storage.add_message(
                    session.id,
                    "user",
                    effective_user_text,
                    model=model_info.id,
                    execution_location=model_info.execution_location,
                    metadata=user_extra_meta,
                )

            # 5. Acquire serial GPU lock with visible queue status.
            if self._lock.locked():
                yield {
                    "type": "status",
                    "stage": "queued",
                    "message": "本机模型正忙，正在排队等待上一轮完成…",
                }

            tool_events: list[ToolEvent] = []
            assistant_chunks: list[str] = []
            thinking_chunks: list[str] = []
            latest_plan_steps: list[dict[str, str]] = []
            ttft_ms: int | None = None
            visible_ttft_ms: int | None = None
            load_ms: int | None = None
            prompt_eval_ms: int | None = None
            eval_ms: int | None = None
            input_tokens: int | None = None
            output_tokens: int | None = None
            final_status: Literal["completed", "cancelled", "timeout", "error"] = "completed"
            error_message: str | None = None

            working_messages: list[dict[str, Any]] = [dict(m) for m in plan.messages]
            allowed_tools = set(req.enabled_tools)
            approved_tools = set(req.approved_tools)
            tool_calls_used = 0
            mid_run_trimmed = 0
            last_tool_sig: str | None = None

            def _record_file_change(**kwargs: Any) -> str:
                rec = self.storage.add_file_change(**kwargs)
                return rec.id

            # Issue 9: Build strictly authorized attachment list for this session/turn
            # (current-turn attachments + live cached attachments previously uploaded in THIS same session).
            authorized_atts: list[StoredAttachment] = list(resolved_attachments)
            seen_att_ids = {a.id for a in authorized_atts}
            expired_tabular: list[str] = []
            for hist_m in reversed(history):
                for att_meta in (hist_m.metadata or {}).get("attachments") or []:
                    if not isinstance(att_meta, dict):
                        continue
                    aid = str(att_meta.get("id") or "")
                    if not aid or aid in seen_att_ids:
                        continue
                    cached = self.attachments.get(aid)
                    if cached is not None:
                        authorized_atts.append(cached)
                        seen_att_ids.add(aid)
                    elif str(att_meta.get("ext") or "").lower() in (".xlsx", ".csv", ".tsv"):
                        nm = str(att_meta.get("name") or aid)
                        if nm not in expired_tabular:
                            expired_tabular.append(nm)

            # Issue 1: Strictly session-scoped original history search callback (ephemeral isolated from SQLite!).
            def _search_current_session_history(**kw: Any) -> dict[str, Any]:
                live_msgs = (
                    self.ephemeral.list_messages(session.id)
                    if is_ephemeral
                    else self.storage.list_messages(session.id)
                )
                # Exclude the just-saved current user prompt from historical recall results
                prior_msgs = [m for m in live_msgs if m.id != user_msg.id]
                comp_ids: set[str] = set()
                if not is_ephemeral:
                    for c in self.storage.list_compactions(session.id, only_active=True):
                        comp_ids.update(c.covered_message_ids)
                recall_budget = max(350, min(1100, int(plan.num_ctx * 0.14)))
                return search_session_history_messages(
                    prior_msgs,
                    query=str(kw.get("query") or ""),
                    mode=kw.get("mode") or "search",
                    start_turn=kw.get("start_turn"),
                    end_turn=kw.get("end_turn"),
                    message_id=kw.get("message_id"),
                    compacted_ids=comp_ids,
                    limit=int(kw.get("limit") or 5),
                    token_budget=recall_budget,
                )

            tool_ctx = ToolRuntimeContext(
                workspace=workspace,
                session_id=session.id,
                run_id=run_id,
                record_change=_record_file_change,
                authorized_attachments=authorized_atts,
                expired_tabular_names=expired_tabular,
                search_history=_search_current_session_history,
            )

            async with self._lock:
                try:
                    max_rounds = req.max_tool_calls + 2
                    for round_idx in range(max_rounds):
                        if cancel_event.is_set():
                            raise asyncio.CancelledError("Cancelled")

                        # Dynamic mid-run budget check so cumulative tool outputs never silently overflow num_ctx.
                        if round_idx > 0:
                            working_messages, trimmed_now = trim_working_messages(
                                working_messages,
                                num_ctx=plan.num_ctx,
                                reserve_output_tokens=plan.reserve_output_tokens,
                                tool_schema_tokens_est=tool_schema_tokens_est,
                            )
                            mid_run_trimmed += trimmed_now

                        yield {
                            "type": "status",
                            "stage": "thinking" if req.think else "generating",
                            "message": (
                                f"步骤 {round_idx + 1}：本机模型正在思考并决定下一步…"
                                if round_idx > 0 or req.think
                                else "本机模型正在生成…"
                            ),
                        }

                        pending_tool_calls: list[dict[str, Any]] = []
                        round_text: list[str] = []

                        # Per-step inference timeout (does NOT count human approval thinking time!).
                        async with asyncio.timeout(req.timeout_s):
                            async for ev in provider.stream(
                                model_info.id,
                                working_messages,
                                num_ctx=plan.num_ctx,
                                think=req.think,
                                tools=tool_schemas if tool_calls_used < req.max_tool_calls else [],
                                capabilities=model_info.capabilities,
                                cancel_event=cancel_event,
                            ):
                                now_ms = int((time.perf_counter() - run_started) * 1000)
                                if t_chunk := ev.get("thinking"):
                                    if ttft_ms is None:
                                        ttft_ms = now_ms
                                    thinking_chunks.append(t_chunk)
                                    yield {"type": "thinking", "text": t_chunk}
                                if text := ev.get("text"):
                                    if ttft_ms is None:
                                        ttft_ms = now_ms
                                    if visible_ttft_ms is None:
                                        visible_ttft_ms = now_ms
                                    round_text.append(text)
                                    assistant_chunks.append(text)
                                    yield {"type": "text", "text": text}
                                if calls := ev.get("tool_calls"):
                                    pending_tool_calls.extend(calls)
                                if ev.get("done"):
                                    if ev.get("input_tokens") is not None:
                                        input_tokens = (input_tokens or 0) + int(ev["input_tokens"])
                                    if ev.get("output_tokens") is not None:
                                        output_tokens = (output_tokens or 0) + int(ev["output_tokens"])
                                    if ev.get("load_ms") is not None and load_ms is None:
                                        load_ms = int(ev["load_ms"])
                                    if ev.get("prompt_eval_ms") is not None:
                                        prompt_eval_ms = (prompt_eval_ms or 0) + int(ev["prompt_eval_ms"])
                                    if ev.get("eval_ms") is not None:
                                        eval_ms = (eval_ms or 0) + int(ev["eval_ms"])

                        if not pending_tool_calls:
                            break

                        working_messages.append(
                            {
                                "role": "assistant",
                                "content": "".join(round_text),
                                "tool_calls": pending_tool_calls,
                            }
                        )

                        for tc in pending_tool_calls:
                            if cancel_event.is_set():
                                raise asyncio.CancelledError("Cancelled")

                            fn = tc.get("function") or {}
                            tool_name = str(fn.get("name", ""))
                            raw_args = fn.get("arguments")
                            sig = f"{tool_name}:{json.dumps(raw_args, sort_keys=True, ensure_ascii=False, default=str)}"

                            # Loop-detection guardrail: prevent repeating the exact same tool call.
                            if tool_name != "update_plan" and sig == last_tool_sig:
                                loop_ev = ToolEvent(
                                    call_id=f"tool_{uuid.uuid4().hex[:8]}",
                                    name=tool_name,
                                    label=tool_name,
                                    status="denied",
                                    reason="检测到连续重复调用相同工具与参数，已拦截以防死循环。",
                                )
                                tool_events.append(loop_ev)
                                yield {"type": "tool_event", "event": loop_ev.model_dump()}
                                working_messages.append(
                                    {
                                        "role": "tool",
                                        "content": (
                                            f"<tool_result name=\"{tool_name}\" status=\"denied\">\n"
                                            "你刚刚已经以完全相同的参数调用过该工具，请直接根据已有结果进入下一步或总结回答。\n"
                                            "</tool_result>"
                                        ),
                                    }
                                )
                                continue
                            last_tool_sig = sig

                            yield {
                                "type": "status",
                                "stage": "tool_running",
                                "message": f"正在执行步骤工具：{tool_name}…",
                            }

                            # Bridge live interactive approval events into the NDJSON stream.
                            out_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

                            async def _request_human_approval(
                                tool_def: ToolDefinition,
                                args_dump: dict[str, Any],
                                preview: ToolPreview,
                            ) -> tuple[bool, str]:
                                approval_id = f"apr_{uuid.uuid4().hex[:8]}"
                                pending = PendingApproval(
                                    id=approval_id,
                                    run_id=run_id,
                                    tool_name=tool_def.name,
                                    label=tool_def.label,
                                    risk_level=tool_def.risk_level,
                                    summary=preview.summary,
                                    diff_preview=preview.diff_preview,
                                    rel_path=preview.rel_path,
                                    arguments=args_dump,
                                )
                                self._pending_approvals[approval_id] = pending
                                await out_queue.put(
                                    {
                                        "type": "approval_required",
                                        "approval_id": approval_id,
                                        "run_id": run_id,
                                        "tool_name": tool_def.name,
                                        "label": tool_def.label,
                                        "risk_level": tool_def.risk_level,
                                        "summary": preview.summary,
                                        "diff_preview": preview.diff_preview,
                                        "rel_path": preview.rel_path,
                                        "arguments": args_dump,
                                    }
                                )
                                await out_queue.put(
                                    {
                                        "type": "status",
                                        "stage": "awaiting_approval",
                                        "message": f"等待你确认：{preview.summary}",
                                    }
                                )
                                try:
                                    approve_task = asyncio.create_task(pending.event.wait())
                                    cancel_task = asyncio.create_task(cancel_event.wait())
                                    done, pend = await asyncio.wait(
                                        {approve_task, cancel_task},
                                        timeout=req.approval_timeout_s,
                                        return_when=asyncio.FIRST_COMPLETED,
                                    )
                                    for t in pend:
                                        t.cancel()
                                    if cancel_event.is_set():
                                        raise asyncio.CancelledError("Cancelled while awaiting approval")
                                    if approve_task in done:
                                        return pending.approved, pending.note
                                    return False, "审批等待超时，已自动拒绝"
                                finally:
                                    self._pending_approvals.pop(approval_id, None)

                            exec_task = asyncio.create_task(
                                self.tools.execute(
                                    tool_name,
                                    raw_args,
                                    allowed_tools=allowed_tools,
                                    approved_tools=approved_tools,
                                    calls_used=tool_calls_used,
                                    max_calls=req.max_tool_calls,
                                    approval_mode=req.approval_mode,
                                    ctx=tool_ctx,
                                    request_approval=_request_human_approval,
                                    cancel_event=cancel_event,
                                )
                            )

                            while not exec_task.done():
                                q_task = asyncio.create_task(out_queue.get())
                                done, pend = await asyncio.wait(
                                    {exec_task, q_task},
                                    return_when=asyncio.FIRST_COMPLETED,
                                )
                                if q_task in done:
                                    yield q_task.result()
                                else:
                                    q_task.cancel()
                            while not out_queue.empty():
                                yield out_queue.get_nowait()

                            result_ev = exec_task.result()
                            if result_ev.status == "completed" and tool_name != "update_plan":
                                tool_calls_used += 1
                            tool_events.append(result_ev)

                            if result_ev.plan_steps is not None:
                                latest_plan_steps = result_ev.plan_steps
                                yield {"type": "plan_update", "steps": latest_plan_steps}
                            else:
                                yield {"type": "tool_event", "event": result_ev.model_dump()}

                            tool_payload = (
                                result_ev.output
                                if result_ev.status == "completed"
                                else json.dumps(
                                    {"status": result_ev.status, "reason": result_ev.reason},
                                    ensure_ascii=False,
                                )
                            )
                            working_messages.append(
                                {
                                    "role": "tool",
                                    "content": (
                                        f"<tool_result name=\"{tool_name}\" status=\"{result_ev.status}\">\n"
                                        f"{tool_payload}\n</tool_result>"
                                    ),
                                }
                            )
                except asyncio.CancelledError:
                    final_status = "cancelled"
                except TimeoutError:
                    final_status = "timeout"
                    error_message = f"单步推理超时（>{int(req.timeout_s)} 秒），请缩短输入或改用标准快答模式重试。"
                except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                    final_status = "error"
                    error_message = f"模型推理中断或失败：{exc}（不会自动切换至其他节点）"

            total_ms = int((time.perf_counter() - run_started) * 1000)
            full_text = "".join(assistant_chunks)
            full_thinking = "".join(thinking_chunks)

            tps: float | None = None
            if output_tokens and output_tokens > 0:
                if eval_ms and eval_ms > 0:
                    tps = round(output_tokens / (eval_ms / 1000.0), 1)
                elif total_ms > (ttft_ms or 0):
                    tps = round(output_tokens / ((total_ms - (ttft_ms or 0)) / 1000.0), 1)

            metrics = {
                "ttft_ms": ttft_ms,
                "visible_ttft_ms": visible_ttft_ms,
                "load_ms": load_ms,
                "prompt_eval_ms": prompt_eval_ms,
                "eval_ms": eval_ms,
                "tps": tps,
                "total_ms": total_ms,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "estimated_input_tokens": plan.estimated_input_tokens,
                "num_ctx": plan.num_ctx,
                "budget_ratio": plan.budget_ratio,
                "trimmed_messages": plan.trimmed_messages + mid_run_trimmed,
                "excluded_memory_count": plan.excluded_memory_count,
                "memory_recalled_count": len(plan.cited_memories),
                "memory_tokens_estimated": plan.memory_tokens_estimated,
                "memory_token_budget": plan.memory_token_budget,
                "memory_context_ratio": plan.memory_context_ratio,
                "memory_retrieval_ms": plan.memory_retrieval_ms,
                "memory_tokens_is_estimate": True,
                "think_enabled": req.think,
                "execution_location": model_info.execution_location,
                "workspace_dir": str(workspace.root),
                "agents_md_loaded": plan.agents_md_loaded,
                "approval_mode": req.approval_mode,
                "attached_doc_count": plan.attached_doc_count,
                "attached_image_count": plan.attached_image_count,
                "truncated_attachment_count": plan.truncated_attachment_count,
                "notebook_id": plan.notebook_id,
                "notebook_title": plan.notebook_title,
                "notebook_mode": plan.notebook_mode,
                "cited_source_count": len(plan.cited_sources),
                "original_history_tokens_est": plan.original_history_tokens_est,
                "pre_trim_demand_tokens_est": plan.pre_trim_demand_tokens_est,
                "pre_trim_budget_ratio": plan.pre_trim_budget_ratio,
                "trimmed_history_tokens_est": plan.trimmed_history_tokens_est,
                "compacted_summary_tokens_est": plan.compacted_summary_tokens_est,
                "injected_history_tokens_est": plan.injected_history_tokens_est,
                "compaction_saved_tokens_est": plan.compaction_saved_tokens_est,
                "active_compaction_count": plan.active_compaction_count,
                "compacted_message_count": plan.compacted_message_count,
                "history_recall_used": plan.history_recall_used,
                "context_pressure_source": plan.context_pressure_source,
                "recommended_compaction_action": plan.recommended_compaction_action,
                "compaction_last_status": self._compaction_statuses.get(session.id),
            }

            msg_meta = {
                "run_id": run_id,
                "cited_memories": plan.cited_memories,
                "cited_sources": plan.cited_sources,
                "notebook_id": plan.notebook_id,
                "notebook_title": plan.notebook_title,
                "notebook_mode": plan.notebook_mode,
                "tool_events": [e.model_dump() for e in tool_events if e.name != "update_plan"],
                "plan_steps": latest_plan_steps,
                "metrics": metrics,
            }

            # Roll back orphan user message when inference failed before producing any reply,
            # so retrying with preserved input never creates duplicate consecutive user turns.
            if final_status in ("error", "timeout") and not full_text.strip():
                if is_ephemeral:
                    self.ephemeral.delete_message(session.id, user_msg.id)
                else:
                    self.storage.delete_message(user_msg.id)
                    if session_was_empty and not self.storage.list_messages(session.id):
                        self.storage.delete_session(session.id, purge_disk=False)

            saved_msg_id: str | None = None
            if full_text.strip() or final_status == "cancelled":
                stored_status: Literal["completed", "cancelled", "error"] = (
                    "completed"
                    if final_status == "completed"
                    else ("cancelled" if final_status == "cancelled" else "error")
                )
                saved_content = full_text if full_text.strip() else "（已手动停止，未生成内容）"
                if is_ephemeral:
                    saved = self.ephemeral.add_message(
                        session.id,
                        "assistant",
                        saved_content,
                        thinking=full_thinking,
                        status=stored_status,
                        model=model_info.id,
                        execution_location=model_info.execution_location,
                        metadata=msg_meta,
                    )
                else:
                    saved = self.storage.add_message(
                        session.id,
                        "assistant",
                        saved_content,
                        thinking=full_thinking,
                        status=stored_status,
                        model=model_info.id,
                        execution_location=model_info.execution_location,
                        metadata=msg_meta,
                    )
                saved_msg_id = saved.id

            if not is_ephemeral:
                if final_status == "completed" and plan.cited_memories:
                    self.storage.record_memory_usage([m["id"] for m in plan.cited_memories])
                self.storage.add_audit_run(
                    RunAuditRecord(
                        id=run_id,
                        session_id=session.id,
                        status=final_status,
                        model=model_info.id,
                        execution_location=model_info.execution_location,
                        trust_zone=model_info.trust_zone,
                        num_ctx=plan.num_ctx,
                        think_enabled=req.think,
                        estimated_input_tokens=plan.estimated_input_tokens,
                        trimmed_messages=plan.trimmed_messages,
                        cited_memory_ids=[m["id"] for m in plan.cited_memories],
                        excluded_memory_count=plan.excluded_memory_count,
                        tool_events=[e.model_dump() for e in tool_events],
                        prompt_snapshot=sanitize_prompt_snapshot(plan.messages),
                        ttft_ms=ttft_ms,
                        visible_ttft_ms=visible_ttft_ms,
                        load_ms=load_ms,
                        total_ms=total_ms,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        error_message=error_message,
                        created_at=utc_now_iso(),
                    ),
                    expected_revision=session.history_revision,
                )

            if not is_ephemeral and final_status == "completed":
                # Schedule idle lossless auto-compaction when context pressure comes from history.
                if (
                    plan.recommended_compaction_action in ("prepare", "auto_compact", "guard")
                    and plan.context_pressure_source != "attachments_or_notebook"
                ):
                    now_mono = time.monotonic()
                    last_c = self._last_auto_compact_at.get(session.id, 0.0)
                    if not last_c or (now_mono - last_c) >= self.compaction_config.auto_cooldown_seconds:
                        self._enqueue_deferred_compaction(
                            {
                                "session_id": session.id,
                                "model": model_info.id,
                                "num_ctx": plan.num_ctx,
                            }
                        )
                        metrics["auto_compaction_scheduled"] = True

            if final_status in ("error", "timeout"):
                yield {
                    "type": "error",
                    "code": "RUN_TIMEOUT" if final_status == "timeout" else "INFERENCE_FAILED",
                    "error": error_message or "生成失败，请检查本机 Ollama 后重试。",
                    "preserve_input": not bool(full_text.strip()),
                    "run_id": run_id,
                    "metrics": metrics,
                }
            else:
                yield {
                    "type": "done",
                    "status": final_status,
                    "run_id": run_id,
                    "session_id": session.id,
                    "session_title": session.title,
                    "user_message_id": user_msg.id,
                    "message_id": saved_msg_id,
                    "ephemeral": is_ephemeral,
                    "notebook_id": plan.notebook_id,
                    "notebook_title": plan.notebook_title,
                    "notebook_mode": plan.notebook_mode,
                    "cited_sources": plan.cited_sources,
                    "cited_memories": plan.cited_memories,
                    "tool_events": [e.model_dump() for e in tool_events if e.name != "update_plan"],
                    "plan_steps": latest_plan_steps,
                    "metrics": metrics,
                }
        finally:
            self._active_runs.pop(run_id, None)
            for aid, pend in list(self._pending_approvals.items()):
                if pend.run_id == run_id:
                    pend.approved = False
                    pend.event.set()
                    self._pending_approvals.pop(aid, None)
            if disconnect_task:
                disconnect_task.cancel()
            if (self._deferred_extractions or self._deferred_compactions) and not self._active_runs:
                self._schedule_idle_resume()
