from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from christmas_eve.context import build_context, trim_working_messages
from christmas_eve.memory import AutoMemoryMode, MemoryManager
from christmas_eve.ollama import MOCK_MODEL_ID, MockModel, Ollama
from christmas_eve.runtime import ModelInfo
from christmas_eve.storage import (
    MemoryCategory,
    MemoryRecord,
    MessageRecord,
    RunAuditRecord,
    SessionRecord,
    Storage,
    utc_now_iso,
)
from christmas_eve.tools import (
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
    "delete_file",
    "get_current_time",
    "analyze_text_structure",
    "safe_calculate",
]


class HarnessRequest(BaseModel):
    session_id: str | None = None
    ephemeral: bool = False
    model: str = Field(min_length=1, max_length=200)
    message: str = Field(min_length=1, max_length=16000)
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
        trust_zone: Literal["local", "mock"],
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
    ) -> None:
        self.storage = storage
        self.ollama = ollama
        self.mock_model = mock_model
        self.tools = tools
        self.default_workspace = Path(default_workspace or tools.default_workspace).resolve()
        self.default_workspace.mkdir(parents=True, exist_ok=True)
        self.system_prompt = system_prompt
        self.safe_mode = bool(safe_mode)
        self.ephemeral = EphemeralStore()
        self.memory_manager = MemoryManager(storage=storage, ollama=ollama, mock_model=mock_model)
        self._lock = asyncio.Lock()
        self._active_runs: dict[str, asyncio.Event] = {}
        self._pending_approvals: dict[str, PendingApproval] = {}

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
    ) -> dict[str, Any]:
        if mode == "manual" or self.is_ephemeral_session(session_id):
            return {"applied": [], "candidates": [], "skipped": True}

        session_title = ""
        if session_id:
            sess = self.storage.get_session(session_id)
            if sess:
                session_title = sess.title

        try:
            _, model_info = await self._resolve_model(model)
        except (ConnectionError, LookupError) as exc:
            return {"applied": [], "candidates": [], "skipped": True, "error": str(exc)}

        try:
            async with self._lock:
                async with asyncio.timeout(45.0):
                    return await self.memory_manager.extract_and_apply(
                        user_message=user_message,
                        assistant_reply=assistant_reply,
                        model_id=model_info.id,
                        num_ctx=num_ctx,
                        mode=mode,
                        session_id=session_id,
                        session_title=session_title,
                        message_id=message_id,
                        capabilities=model_info.capabilities,
                    )
        except (TimeoutError, Exception) as exc:
            return {"applied": [], "candidates": [], "skipped": True, "error": str(exc)}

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
            updated = self.storage.update_memory(
                cand.target_memory_id,
                content=final_content,
                category=final_category,
                scope=final_scope,
                source_note=note,
                confidence=cand.confidence,
                origin="auto",
            )
            if updated:
                self.storage.resolve_memory_candidate(candidate_id, "accepted")
                return {
                    "op": "update",
                    "memory": updated.model_dump(),
                    "candidate_id": candidate_id,
                }

        created = self.storage.create_memory(
            final_content,
            category=final_category,
            scope=final_scope,
            source_session_id=cand.source_session_id,
            source_message_id=cand.source_message_id,
            source_note=note,
            confidence=cand.confidence,
            origin="auto",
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

        ws = WorkspaceSandbox(Path(change.workspace_dir))
        target, rel = ws.resolve_path(change.rel_path)

        # Conflict check: warn before overwriting edits the user made after the AI touched the file.
        if not force:
            if change.action in ("create", "edit"):
                if target.is_file():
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
        }

    def compact_session(self, session_id: str, keep_tail: int = 4) -> dict[str, Any]:
        if self.is_ephemeral_session(session_id):
            raise ValueError("临时对话不支持压缩，清空即可。")
        sess = self.storage.get_session(session_id)
        if not sess:
            raise LookupError("找不到指定会话")
        msgs = self.storage.list_messages(session_id)
        if len(msgs) <= keep_tail + 1:
            return {"compacted": 0, "kept": len(msgs), "message": "对话还很短，暂不需要压缩。"}
        older = msgs[:-keep_tail]
        lines = []
        for m in older:
            role_cn = "用户" if m.role == "user" else "助手"
            snippet = m.content.strip().replace("\n", " ")[:120]
            lines.append(f"- {role_cn}：{snippet}")
        summary = "\n".join(lines[-20:])
        res = self.storage.replace_messages_with_compacted(session_id, summary, keep_tail=keep_tail)
        return {**res, "message": f"已折叠 {res['compacted']} 条早期消息，保留最近 {keep_tail} 条原文。"}

    def decide_approval(self, approval_id: str, *, approve: bool, note: str = "") -> bool:
        pending = self._pending_approvals.get(approval_id)
        if not pending:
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
        return {
            "ollama_online": ollama_online,
            "ollama_error": ollama_error,
            "models": [m.model_dump() for m in all_models],
        }

    async def _resolve_model(self, model_id: str) -> tuple[Ollama | MockModel, ModelInfo]:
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
    ) -> tuple[SessionRecord, bool]:
        if req.ephemeral or self.is_ephemeral_session(req.session_id):
            if req.session_id and (existing := self.ephemeral.get(req.session_id)):
                history = self.ephemeral.list_messages(existing.id)
                if history and existing.trust_zone != trust_zone:
                    raise PermissionError(
                        "不同执行位置之间禁止共享同一段对话历史，请新建对话后再切换。"
                    )
                existing.trust_zone = trust_zone
                existing.model = req.model
                existing.workspace_dir = workspace_dir
                return existing, True
            return (
                self.ephemeral.create(trust_zone=trust_zone, model=req.model, workspace_dir=workspace_dir),
                True,
            )

        if req.session_id:
            existing = self.storage.get_session(req.session_id)
            if not existing:
                raise LookupError("找不到指定会话，请新建对话。")
            history = self.storage.list_messages(existing.id)
            if history and existing.trust_zone != trust_zone:
                raise PermissionError(
                    "不同执行位置之间禁止共享同一段对话历史，请新建对话后再切换。"
                )
            updated = self.storage.update_session(
                existing.id,
                model=req.model,
                trust_zone=trust_zone,
                workspace_dir=workspace_dir,
            )
            return updated or existing, False

        title = req.message.strip().replace("\n", " ")[:24] or "新对话"
        created = self.storage.create_session(
            title=title,
            trust_zone=trust_zone,
            model=req.model,
            workspace_dir=workspace_dir,
        )
        return created, False

    async def run_stream(
        self,
        req: HarnessRequest,
        *,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        cancel_event = asyncio.Event()
        self._active_runs[run_id] = cancel_event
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

            # 2. Session resolution & trust-zone boundary check.
            try:
                session, is_ephemeral = self._get_or_create_session(
                    req,
                    model_info.trust_zone,
                    str(workspace.root),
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

            yield {
                "type": "run_started",
                "run_id": run_id,
                "session_id": session.id,
                "session_title": session.title,
                "ephemeral": is_ephemeral,
                "model": model_info.id,
                "trust_zone": model_info.trust_zone,
                "execution_location": model_info.execution_location,
                "workspace_dir": str(workspace.root),
                "approval_mode": req.approval_mode,
                "agents_md": agents_name,
            }

            # 3. Load history & memories, build budgeted context plan.
            history = (
                self.ephemeral.list_messages(session.id)
                if is_ephemeral
                else self.storage.list_messages(session.id)
            )
            memories = self.storage.list_memories(only_enabled=True)
            plan = build_context(
                system_instruction=self.system_prompt,
                history_messages=history,
                user_text=req.message,
                memories=memories,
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
            )

            yield {
                "type": "context_ready",
                "cited_memories": plan.cited_memories,
                "excluded_memory_count": plan.excluded_memory_count,
                "trimmed_messages": plan.trimmed_messages,
                "estimated_input_tokens": plan.estimated_input_tokens,
                "num_ctx": plan.num_ctx,
                "reserve_output_tokens": plan.reserve_output_tokens,
                "budget_ratio": plan.budget_ratio,
                "agents_md_loaded": plan.agents_md_loaded,
            }

            # 4. Save user message (rolled back below if inference fails with empty response).
            session_was_empty = len(history) == 0
            if is_ephemeral:
                user_msg = self.ephemeral.add_message(
                    session.id,
                    "user",
                    req.message.strip(),
                    model=model_info.id,
                    execution_location=model_info.execution_location,
                )
            else:
                if session_was_empty and session.title == "新对话":
                    new_title = req.message.strip().replace("\n", " ")[:24] or "新对话"
                    self.storage.update_session(session.id, title=new_title)
                    session.title = new_title
                user_msg = self.storage.add_message(
                    session.id,
                    "user",
                    req.message.strip(),
                    model=model_info.id,
                    execution_location=model_info.execution_location,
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
            tool_schemas = (
                self.tools.to_ollama_schemas(req.enabled_tools)
                if req.max_tool_calls > 0 and req.enabled_tools
                else []
            )
            allowed_tools = set(req.enabled_tools)
            approved_tools = set(req.approved_tools)
            tool_calls_used = 0
            mid_run_trimmed = 0
            last_tool_sig: str | None = None

            def _record_file_change(**kwargs: Any) -> str:
                rec = self.storage.add_file_change(**kwargs)
                return rec.id

            tool_ctx = ToolRuntimeContext(
                workspace=workspace,
                session_id=session.id,
                run_id=run_id,
                record_change=_record_file_change,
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
                "think_enabled": req.think,
                "execution_location": model_info.execution_location,
                "workspace_dir": str(workspace.root),
                "agents_md_loaded": plan.agents_md_loaded,
                "approval_mode": req.approval_mode,
            }

            msg_meta = {
                "run_id": run_id,
                "cited_memories": plan.cited_memories,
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
                        prompt_snapshot=plan.messages,
                        ttft_ms=ttft_ms,
                        visible_ttft_ms=visible_ttft_ms,
                        load_ms=load_ms,
                        total_ms=total_ms,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        error_message=error_message,
                        created_at=utc_now_iso(),
                    )
                )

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
