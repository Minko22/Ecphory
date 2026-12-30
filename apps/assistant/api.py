from __future__ import annotations

import json
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from christmas_eve.harness import AgentHarness, FileConflictError, HarnessRequest
from christmas_eve.memory import AutoMemoryMode
from christmas_eve.ollama import MockModel, Ollama
from christmas_eve.runtime import Chat, respond
from christmas_eve.storage import MemoryCategory, Storage
from christmas_eve.tools import create_default_registry, ensure_sample_workspace


class CreateSessionBody(BaseModel):
    title: str = Field(default="新对话", max_length=120)
    mode: Literal["normal", "ephemeral"] = "normal"
    trust_zone: Literal["local", "mock"] = "local"
    model: str | None = None


class UpdateSessionBody(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class RevertChangeBody(BaseModel):
    force: bool = False


class CreateMemoryBody(BaseModel):
    content: str = Field(min_length=1, max_length=2000)
    category: MemoryCategory = "preference"
    scope: str = Field(default="global", max_length=80)
    source_session_id: str | None = None
    source_message_id: str | None = None
    source_note: str = Field(default="手动保存", max_length=200)


class UpdateMemoryBody(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=2000)
    category: MemoryCategory | None = None
    scope: str | None = Field(default=None, max_length=80)
    enabled: bool | None = None
    source_note: str | None = Field(default=None, max_length=200)


class ExtractMemoryBody(BaseModel):
    session_id: str | None = None
    message_id: str | None = None
    user_message: str = Field(min_length=1, max_length=16000)
    assistant_reply: str = Field(default="", max_length=16000)
    model: str = Field(min_length=1, max_length=200)
    num_ctx: int = Field(default=8192, ge=2048, le=65536)
    mode: AutoMemoryMode = "auto"


class AcceptCandidateBody(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=2000)
    category: MemoryCategory | None = None
    scope: str | None = Field(default=None, max_length=80)


class SetWorkspaceBody(BaseModel):
    workspace_dir: str = Field(min_length=1, max_length=400)


class ApprovalDecisionBody(BaseModel):
    decision: Literal["approve", "reject"]
    note: str = Field(default="", max_length=500)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@asynccontextmanager
async def lifespan(app: FastAPI):
    port = int(os.getenv("CE_OLLAMA_PORT", "11434"))
    data_dir = Path(os.getenv("CE_DATA_DIR", str(_repo_root() / "data")))
    workspace_dir = Path(os.getenv("CE_WORKSPACE_DIR", str(data_dir / "workspace")))
    if os.getenv("CE_SEED_WORKSPACE") == "1":
        ensure_sample_workspace(workspace_dir)
    else:
        workspace_dir.mkdir(parents=True, exist_ok=True)

    system_prompt = os.getenv("CE_SYSTEM_PROMPT", "")
    safe_mode = os.getenv("CE_SAFE_MODE", "0") == "1"
    storage = Storage(data_dir / "assistant.db")
    tools = create_default_registry(workspace_dir, drafts_dir=data_dir / "drafts")
    mock_model = MockModel(chunk_delay_s=float(os.getenv("CE_MOCK_DELAY_S", "0.012")))

    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{port}",
        trust_env=False,
        timeout=httpx.Timeout(connect=5.0, read=240.0, write=15.0, pool=5.0),
    ) as client:
        ollama = Ollama(client)
        app.state.provider = ollama
        app.state.storage = storage
        app.state.tools = tools
        app.state.safe_mode = safe_mode
        app.state.harness = AgentHarness(
            storage=storage,
            ollama=ollama,
            mock_model=mock_model,
            tools=tools,
            default_workspace=workspace_dir,
            system_prompt=system_prompt,
            safe_mode=safe_mode,
        )
        app.state.token = secrets.token_urlsafe(24)
        yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'none'; "
        "form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    for k, v in _SECURITY_HEADERS.items():
        response.headers.setdefault(k, v)
    return response


def _check_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin and origin != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "仅允许同源请求")


def _check_auth(request: Request) -> None:
    _check_origin(request)
    if os.getenv("CE_DISABLE_TOKEN_AUTH") == "1":
        return
    token = request.headers.get("x-ce-token") or ""
    expected = getattr(request.app.state, "token", None)
    if expected and not secrets.compare_digest(token, expected):
        raise HTTPException(403, "本机访问凭证无效或缺失，请从助手页面打开使用。")


@app.get("/")
def home(request: Request):
    html_path = Path(__file__).with_name("index.html")
    raw = html_path.read_text(encoding="utf-8")
    token = getattr(request.app.state, "token", "")
    injected = raw.replace("__CE_SESSION_TOKEN__", token)
    return HTMLResponse(injected, headers={"X-CE-Token": token, "Cache-Control": "no-store"})


@app.get("/api/bootstrap")
async def bootstrap(request: Request):
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    storage: Storage = request.app.state.storage
    discovery = await harness.discover_models()
    return {
        **discovery,
        "safe_mode": bool(harness.safe_mode),
        "tools": harness.tools.list_tools(),
        "workspace": harness.inspect_workspace(),
        "sessions": [s.model_dump() for s in storage.list_sessions()],
        "memories": [m.model_dump() for m in storage.list_memories()],
        "memory_candidates": [c.model_dump() for c in storage.list_memory_candidates(status="pending")],
        "recent_runs": [r.model_dump() for r in storage.list_audit_runs(limit=15)],
        "recent_changes": [c.model_dump() for c in storage.list_file_changes(limit=20)],
    }


@app.get("/api/models")
async def models(request: Request):
    _check_auth(request)
    try:
        return await request.app.state.provider.models()
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(503, "无法读取 Ollama 模型，请检查本地服务。") from exc


@app.get("/api/models/detail")
async def models_detail(request: Request):
    _check_auth(request)
    return await request.app.state.harness.discover_models()


@app.get("/api/tools")
async def list_tools(request: Request):
    _check_auth(request)
    return request.app.state.harness.tools.list_tools()


# --- Workspace & File Preview / Undo ---


@app.get("/api/workspace")
async def get_workspace(request: Request):
    _check_auth(request)
    return request.app.state.harness.inspect_workspace()


@app.post("/api/workspace")
async def set_workspace(body: SetWorkspaceBody, request: Request):
    _check_auth(request)
    try:
        return request.app.state.harness.set_default_workspace(body.workspace_dir)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/workspace/file")
async def read_workspace_file(path: str, request: Request):
    _check_auth(request)
    ws = request.app.state.harness.resolve_workspace()
    try:
        target, rel = ws.resolve_path(path)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not target.is_file():
        raise HTTPException(404, f"文件不存在：{rel}")
    text = target.read_text(encoding="utf-8", errors="replace")
    return {"path": rel, "content": text[:80_000], "truncated": len(text) > 80_000}


@app.get("/api/changes")
async def list_changes(request: Request, limit: int = 20):
    _check_auth(request)
    return [c.model_dump() for c in request.app.state.storage.list_file_changes(limit=max(1, min(limit, 50)))]


@app.post("/api/changes/{change_id}/revert")
async def revert_change(change_id: str, request: Request, body: RevertChangeBody | None = None):
    _check_auth(request)
    force = bool(body.force) if body else False
    try:
        return request.app.state.harness.revert_file_change(change_id, force=force)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except FileConflictError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


# --- Interactive Approval Gate ---


@app.post("/api/approvals/{approval_id}")
async def resolve_approval(approval_id: str, body: ApprovalDecisionBody, request: Request):
    _check_auth(request)
    ok = request.app.state.harness.decide_approval(
        approval_id,
        approve=(body.decision == "approve"),
        note=body.note,
    )
    if not ok:
        raise HTTPException(404, "该审批请求已失效或已处理")
    return {"approval_id": approval_id, "decision": body.decision}


# --- Sessions & Context Compaction ---


@app.get("/api/sessions")
async def list_sessions(request: Request):
    _check_auth(request)
    return [s.model_dump() for s in request.app.state.storage.list_sessions()]


@app.post("/api/sessions")
async def create_session(body: CreateSessionBody, request: Request):
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    ws_dir = str(harness.default_workspace)
    if body.mode == "ephemeral":
        rec = harness.ephemeral.create(trust_zone=body.trust_zone, model=body.model, workspace_dir=ws_dir)
        return rec.model_dump()
    rec = request.app.state.storage.create_session(
        title=body.title,
        trust_zone=body.trust_zone,
        model=body.model,
        workspace_dir=ws_dir,
    )
    return rec.model_dump()


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str, request: Request):
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    if harness.is_ephemeral_session(session_id):
        sess = harness.ephemeral.get(session_id)
        if not sess:
            raise HTTPException(404, "临时会话不存在或已清空")
        return {
            "session": sess.model_dump(),
            "messages": [m.model_dump() for m in harness.ephemeral.list_messages(session_id)],
        }
    sess = request.app.state.storage.get_session(session_id)
    if not sess:
        raise HTTPException(404, "找不到该对话")
    return {
        "session": sess.model_dump(),
        "messages": [m.model_dump() for m in request.app.state.storage.list_messages(session_id)],
    }


@app.patch("/api/sessions/{session_id}")
async def rename_session(session_id: str, body: UpdateSessionBody, request: Request):
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    if harness.is_ephemeral_session(session_id):
        sess = harness.ephemeral.get(session_id)
        if not sess:
            raise HTTPException(404, "临时会话不存在")
        sess.title = body.title.strip()
        return sess.model_dump()
    updated = request.app.state.storage.update_session(session_id, title=body.title)
    if not updated:
        raise HTTPException(404, "找不到该对话")
    return updated.model_dump()


@app.post("/api/sessions/{session_id}/rewind")
async def rewind_last_turn(session_id: str, request: Request):
    """Remove the latest assistant + user exchange so the client can cleanly regenerate or edit-resend."""
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    is_eph = harness.is_ephemeral_session(session_id)
    msgs = harness.ephemeral.list_messages(session_id) if is_eph else request.app.state.storage.list_messages(session_id)
    if not msgs:
        raise HTTPException(400, "当前对话没有可重发的消息")
    removed_ids: list[str] = []
    last_user_content = ""
    if msgs[-1].role == "assistant":
        removed_ids.append(msgs[-1].id)
        msgs = msgs[:-1]
    if msgs and msgs[-1].role == "user":
        last_user_content = msgs[-1].content
        removed_ids.append(msgs[-1].id)
    for mid in removed_ids:
        if is_eph:
            harness.ephemeral.delete_message(session_id, mid)
        else:
            request.app.state.storage.delete_message(mid)
    return {"rewound": len(removed_ids), "user_content": last_user_content}


@app.post("/api/sessions/{session_id}/compact")
async def compact_session(session_id: str, request: Request):
    _check_auth(request)
    try:
        return request.app.state.harness.compact_session(session_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str, request: Request):
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    if harness.is_ephemeral_session(session_id):
        harness.ephemeral.delete(session_id)
        return {"deleted": True}
    deleted = request.app.state.storage.delete_session(session_id, purge_disk=True)
    if not deleted:
        raise HTTPException(404, "找不到该对话")
    return {"deleted": True}


# --- Memories ---


@app.get("/api/memories")
async def list_memories(request: Request):
    _check_auth(request)
    return [m.model_dump() for m in request.app.state.storage.list_memories()]


@app.post("/api/memories")
async def create_memory(body: CreateMemoryBody, request: Request):
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    if harness.is_ephemeral_session(body.source_session_id):
        raise HTTPException(400, "临时对话禁止写入长期记忆。")
    rec = request.app.state.storage.create_memory(
        body.content,
        category=body.category,
        scope=body.scope,
        source_session_id=body.source_session_id,
        source_message_id=body.source_message_id,
        source_note=body.source_note,
    )
    return rec.model_dump()


@app.patch("/api/memories/{memory_id}")
async def update_memory(memory_id: str, body: UpdateMemoryBody, request: Request):
    _check_auth(request)
    updated = request.app.state.storage.update_memory(
        memory_id,
        content=body.content,
        category=body.category,
        scope=body.scope,
        enabled=body.enabled,
        source_note=body.source_note,
    )
    if not updated:
        raise HTTPException(404, "找不到该记忆条目")
    return updated.model_dump()


@app.delete("/api/memories/{memory_id}")
async def delete_memory(memory_id: str, request: Request):
    _check_auth(request)
    deleted = request.app.state.storage.delete_memory(memory_id, purge_disk=True)
    if not deleted:
        raise HTTPException(404, "找不到该记忆条目")
    return {"deleted": True, "purged": True}


@app.post("/api/memories/{memory_id}/revert")
async def revert_memory(memory_id: str, request: Request):
    _check_auth(request)
    reverted = request.app.state.harness.revert_memory(memory_id)
    if not reverted:
        raise HTTPException(404, "找不到该记忆条目，或没有可恢复的历史版本")
    return reverted.model_dump()


@app.post("/api/memories/extract")
async def extract_memories(body: ExtractMemoryBody, request: Request):
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    return await harness.extract_memories_for_turn(
        user_message=body.user_message,
        assistant_reply=body.assistant_reply,
        model=body.model,
        num_ctx=body.num_ctx,
        mode=body.mode,
        session_id=body.session_id,
        message_id=body.message_id,
    )


@app.get("/api/memory-candidates")
async def list_memory_candidates(request: Request):
    _check_auth(request)
    return [c.model_dump() for c in request.app.state.storage.list_memory_candidates(status="pending")]


@app.post("/api/memory-candidates/{candidate_id}/accept")
async def accept_memory_candidate(
    candidate_id: str,
    request: Request,
    body: AcceptCandidateBody | None = None,
):
    _check_auth(request)
    try:
        return request.app.state.harness.accept_memory_candidate(
            candidate_id,
            content=body.content if body else None,
            category=body.category if body else None,
            scope=body.scope if body else None,
        )
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/memory-candidates/{candidate_id}/dismiss")
async def dismiss_memory_candidate(candidate_id: str, request: Request):
    _check_auth(request)
    ok = request.app.state.harness.dismiss_memory_candidate(candidate_id)
    if not ok:
        raise HTTPException(404, "找不到该待确认记忆建议")
    return {"dismissed": True}


# --- Audit Runs & Cancellation ---


@app.get("/api/runs")
async def list_runs(request: Request, session_id: str | None = None, limit: int = 20):
    _check_auth(request)
    runs = request.app.state.storage.list_audit_runs(
        session_id=session_id,
        limit=max(1, min(limit, 100)),
    )
    return [r.model_dump() for r in runs]


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str, request: Request):
    _check_auth(request)
    rec = request.app.state.storage.get_audit_run(run_id)
    if not rec:
        raise HTTPException(404, "找不到该运行记录")
    return rec.model_dump()


@app.post("/api/runs/{run_id}/cancel")
async def cancel_run(run_id: str, request: Request):
    _check_auth(request)
    cancelled = request.app.state.harness.cancel_run(run_id)
    return {"run_id": run_id, "cancelled": cancelled}


# --- Harness Chat Stream ---


@app.post("/api/harness/chat")
async def harness_chat(body: HarnessRequest, request: Request):
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness

    async def events():
        async for ev in harness.run_stream(body, is_disconnected=request.is_disconnected):
            yield json.dumps(ev, ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


# --- Backward-Compatible Simple Chat Endpoint ---


@app.post("/api/chat")
async def legacy_chat(body: Chat, request: Request):
    _check_auth(request)
    if body.model not in await models(request):
        raise HTTPException(400, "请选择已安装的本地模型")
    prompt = os.getenv("CE_SYSTEM_PROMPT", "你是「圣诞前夜」项目中的 Ecphory。请使用用户的语言回答。")
    harness: AgentHarness = request.app.state.harness

    async def events():
        try:
            async with harness._lock:
                async for event in respond(request.app.state.provider, body, prompt):
                    yield json.dumps(event, ensure_ascii=False) + "\n"
        except (httpx.HTTPError, ValueError, TimeoutError, KeyError, TypeError):
            yield json.dumps({"error": "生成失败或中断，请检查 Ollama 后重试。"}, ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")
