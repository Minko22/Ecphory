from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import sqlite3
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import quote, unquote

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from christmas_eve.backup import (
    MAX_RESTORE_ZIP_BYTES,
    BackupError,
    create_personal_backup_zip,
    export_all_sessions_payload,
    export_memories_payload,
    export_notebooks_payload,
    export_session_payload,
    restore_personal_backup_zip,
)
from christmas_eve.document_export import (
    ExportFormat,
    SheetData,
    export_document_bytes,
    format_notebook_as_markdown,
    format_session_as_markdown,
)
from christmas_eve.documents import (
    LEGACY_OFFICE_HINTS,
    MAX_DOCUMENT_BYTES,
    is_image_file,
    is_office_document,
    is_tabular_file,
    parse_file_path,
)
from christmas_eve.cloud import Profile, CloudError
from christmas_eve.harness import AgentHarness, FileConflictError, HarnessRequest
from christmas_eve.memory import AutoMemoryMode
from christmas_eve.notebooks import STUDIO_PRESETS
from christmas_eve.ocr import (
    MAX_OCR_IMAGE_BYTES,
    MAX_OCR_PDF_BYTES,
    OcrJobManager,
    get_default_ocr_provider,
    ocr_image_bytes,
    ocr_pdf_bytes,
)
from christmas_eve.ollama import MockModel, Ollama
from christmas_eve.runtime import Chat, respond
from christmas_eve.search import SearchScope, SearchSort, search_all
from christmas_eve.table_analysis import (
    TableAnalysisSpec,
    analyze_table_bytes,
    export_analysis_result_bytes,
)
from christmas_eve.storage import (
    CompactionStaleError,
    MemoryCapacityError,
    MemoryCategory,
    NotebookNoteKind,
    Storage,
)
from christmas_eve.tools import create_default_registry, ensure_sample_workspace
from christmas_eve.updater import UpdateError, Updater
from christmas_eve.version import RESTART_EXIT_CODE


class CreateSessionBody(BaseModel):
    title: str = Field(default="新对话", max_length=120)
    mode: Literal["normal", "ephemeral"] = "normal"
    trust_zone: Literal["local", "mock"] = "local"
    model: str | None = None


class UpdateSessionBody(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class CompactSessionBody(BaseModel):
    keep_tail: int | None = Field(default=None, ge=2, le=24)
    model: str | None = Field(default=None, max_length=200)
    num_ctx: int = Field(default=8192, ge=2048, le=65536)


class UpdateMessageBody(BaseModel):
    content: str = Field(min_length=1, max_length=16000)


class RewindToMessageBody(BaseModel):
    inclusive: bool = False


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
    debounce_ms: int | None = Field(default=None, ge=0, le=10000)


class MemorySettingsBody(BaseModel):
    capacity: int = Field(ge=10, le=2000)


class MergeMemoriesBody(BaseModel):
    keep_id: str = Field(min_length=1, max_length=64)
    remove_ids: list[str] = Field(min_length=1, max_length=20)
    merged_content: str = Field(min_length=1, max_length=500)
    confirmed: bool = False
    versions: dict[str, str] = Field(default_factory=dict)


class AcceptCandidateBody(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=2000)
    category: MemoryCategory | None = None
    scope: str | None = Field(default=None, max_length=80)


class SetWorkspaceBody(BaseModel):
    workspace_dir: str = Field(min_length=1, max_length=400)


class AttachWorkspaceFileBody(BaseModel):
    path: str = Field(min_length=1, max_length=400)
    workspace_dir: str | None = Field(default=None, max_length=400)


class ApprovalDecisionBody(BaseModel):
    decision: Literal["approve", "reject"]
    note: str = Field(default="", max_length=500)


class ApplyUpdateBody(BaseModel):
    include_prerelease: bool = True
    allow_git_overwrite: bool = False


class CreateNotebookBody(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    instructions: str = Field(default="", max_length=2000)


class UpdateNotebookBody(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)
    instructions: str | None = Field(default=None, max_length=2000)


class CreateNotebookTextSourceBody(BaseModel):
    title: str = Field(min_length=1, max_length=180)
    content: str = Field(min_length=1, max_length=80000)


class UpdateNotebookSourceBody(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=180)
    enabled: bool | None = None
    content: str | None = Field(default=None, min_length=1, max_length=80000)


class CreateNotebookNoteBody(BaseModel):
    title: str = Field(min_length=1, max_length=160)
    content: str = Field(min_length=1, max_length=40000)
    kind: NotebookNoteKind = "note"
    pinned: bool = False
    source_message_id: str | None = None


class UpdateNotebookNoteBody(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=160)
    content: str | None = Field(default=None, min_length=1, max_length=40000)
    pinned: bool | None = None


class ExportSheetBody(BaseModel):
    name: str = Field(default="工作表1", max_length=31)
    headers: list[str] = Field(default_factory=list, max_length=100)
    rows: list[list] = Field(default_factory=list, max_length=10000)


class ExportDocumentBody(BaseModel):
    format: ExportFormat = "docx"
    title: str = Field(default="Ecphory 导出文档", max_length=120)
    content: str = Field(default="", max_length=200_000)
    sheets: list[ExportSheetBody] = Field(default_factory=list, max_length=20)


class TableAnalyzeBody(BaseModel):
    attachment_id: str | None = Field(default=None, max_length=64)
    workspace_path: str | None = Field(default=None, max_length=400)
    spec: TableAnalysisSpec = Field(default_factory=TableAnalysisSpec)
    export_format: Literal["json", "xlsx", "csv"] = "json"


class CreateTextAttachmentBody(BaseModel):
    filename: str = Field(min_length=1, max_length=180)
    text: str = Field(min_length=1, max_length=120_000)
    summary: str = Field(default="", max_length=240)
    meta: dict = Field(default_factory=dict)


class UpdatePreferencesBody(BaseModel):
    theme: str | None = Field(default=None, max_length=20)
    send: str | None = Field(default=None, max_length=20)
    memory: str | None = Field(default=None, max_length=20)
    memory_mode: str | None = Field(default=None, max_length=20)
    include_prerelease: str | None = Field(default=None, max_length=20)


class RestoreGate:
    """Application-level restore barrier: blocks concurrent writes & drains in-flight mutations during restore."""

    def __init__(self) -> None:
        self.restoring: bool = False
        self._in_flight_writes: int = 0
        self._writes_drained: asyncio.Event = asyncio.Event()
        self._writes_drained.set()
        self._restore_lock: asyncio.Lock = asyncio.Lock()

    def try_enter_write(self) -> bool:
        if self.restoring:
            return False
        self._in_flight_writes += 1
        self._writes_drained.clear()
        return True

    def exit_write(self) -> None:
        self._in_flight_writes = max(0, self._in_flight_writes - 1)
        if self._in_flight_writes == 0:
            self._writes_drained.set()

    async def wait_writes_drained(self, timeout_s: float = 10.0) -> None:
        await asyncio.wait_for(self._writes_drained.wait(), timeout=timeout_s)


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
        if os.getenv("CE_DISABLE_TOKEN_AUTH") == "1":
            app.state.harness.cloud = None
        app.state.updater = Updater(
            install_root=_repo_root(),
            db_path=storage.db_path,
            safe_mode=safe_mode,
        )
        app.state.ocr_jobs = OcrJobManager()
        app.state.restore_gate = RestoreGate()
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
    gate: RestoreGate | None = getattr(request.app.state, "restore_gate", None)
    is_mutating = request.method in ("POST", "PATCH", "PUT", "DELETE")
    is_restore_route = request.url.path == "/api/data/restore"
    tracked = False
    if gate is not None and is_mutating and not is_restore_route:
        if not gate.try_enter_write():
            resp = JSONResponse(
                status_code=409,
                content={"detail": "正在恢复个人数据备份，当前暂不接受新的写入或对话，请等待恢复完成后刷新页面。"},
            )
            for k, v in _SECURITY_HEADERS.items():
                resp.headers.setdefault(k, v)
            return resp
        tracked = True
    try:
        response = await call_next(request)
    finally:
        if tracked and gate is not None:
            gate.exit_write()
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
    updater: Updater = request.app.state.updater
    discovery = await harness.discover_models()
    return {
        **discovery,
        "app_version": updater.current_version,
        "update_repo": updater.repo,
        "is_git_repo": updater.is_git_repo,
        "managed_restart": updater.managed_restart,
        "safe_mode": bool(harness.safe_mode),
        "tools": harness.tools.list_tools(),
        "workspace": harness.inspect_workspace(),
        "sessions": [s.model_dump() for s in storage.list_sessions()],
        "notebooks": [n.model_dump() for n in storage.list_notebooks()],
        "studio_presets": STUDIO_PRESETS,
        "memories": [m.model_dump() for m in storage.list_memories()],
        "memory_stats": harness.get_memory_stats(),
        "memory_candidates": [c.model_dump() for c in storage.list_memory_candidates(status="pending")],
        "recent_runs": [r.model_dump() for r in storage.list_audit_runs(limit=15)],
        "recent_changes": [c.model_dump() for c in storage.list_file_changes(limit=20)],
        "ocr_status": await asyncio.to_thread(get_default_ocr_provider().get_status),
        "ui_preferences": storage.get_ui_preferences(),
    }


@app.get("/api/preferences")
async def get_preferences(request: Request):
    _check_auth(request)
    return request.app.state.storage.get_ui_preferences()


@app.patch("/api/preferences")
async def update_preferences(body: UpdatePreferencesBody, request: Request):
    _check_auth(request)
    patch = body.model_dump(exclude_none=True)
    return request.app.state.storage.set_ui_preferences(patch)


def _cloud(request: Request):
    _check_auth(request)
    service = request.app.state.harness.cloud
    if service is None or os.getenv("CE_DISABLE_TOKEN_AUTH") == "1":
        raise HTTPException(403, "安全演示模式或未启用本机验证时，不能使用云端服务。")
    return service


async def _profile(request: Request):
    # Do not echo submitted secrets in FastAPI validation details.
    try:
        return Profile.model_validate_json(await request.body())
    except ValueError:
        raise HTTPException(400, "请检查密钥、模型名称和 HTTPS 基础地址。不要填写完整聊天路径或查询参数。") from None


@app.get("/api/cloud")
async def list_cloud(request: Request):
    return _cloud(request).describe()


@app.post("/api/cloud/models")
async def cloud_model_list(request: Request):
    service = _cloud(request)
    profile = await _profile(request)
    try:
        return {"models": await service.list_models(profile)}
    except CloudError as exc:
        raise HTTPException(400, str(exc)) from None


@app.post("/api/cloud/test")
async def test_cloud(request: Request):
    service = _cloud(request)
    profile = await _profile(request)
    try:
        await service.test(profile)
    except (CloudError, TimeoutError) as exc:
        raise HTTPException(400, str(exc) or "测试连接超时。") from None
    return {"ok": True}


@app.post("/api/cloud")
async def add_cloud(request: Request, save: bool = False):
    service = _cloud(request)
    profile = await _profile(request)
    try:
        return {"id": service.add(profile, save)}
    except CloudError as exc:
        raise HTTPException(400, str(exc)) from None
    except OSError:
        raise HTTPException(400, "无法写入密钥文件，请检查权限或仅本次运行使用。") from None


@app.delete("/api/cloud/{uid}")
async def remove_cloud(uid: str, request: Request):
    service = _cloud(request)
    try:
        service.remove(uid)
    except CloudError as exc:
        raise HTTPException(404, str(exc)) from None
    except OSError:
        raise HTTPException(400, "无法删除密钥文件，请检查权限。") from None
    return {"ok": True}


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


# --- Auto-Update (Check & Safe One-Click Upgrade) ---


def _flush_db_before_exit(db_path: Path) -> None:
    if not db_path.exists():
        return
    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        try:
            conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
        finally:
            conn.close()
    except sqlite3.Error:
        pass


async def _delayed_managed_restart(db_path: Path, delay_s: float = 0.6) -> None:
    await asyncio.sleep(delay_s)
    _flush_db_before_exit(db_path)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(RESTART_EXIT_CODE)


@app.get("/api/updates/check")
async def check_updates(request: Request, include_prerelease: bool = True):
    _check_auth(request)
    updater: Updater = request.app.state.updater
    try:
        result = await updater.check_for_updates(include_prerelease=include_prerelease)
    except UpdateError as exc:
        raise HTTPException(502, str(exc)) from exc
    return result.model_dump()


@app.post("/api/updates/apply")
async def apply_update(request: Request, body: ApplyUpdateBody | None = None):
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    updater: Updater = request.app.state.updater
    if harness._active_runs or harness._lock.locked():
        raise HTTPException(409, "当前有对话正在生成中，请等本轮完成或停止后再升级。")

    opts = body or ApplyUpdateBody()
    try:
        result = await updater.apply_update(
            include_prerelease=opts.include_prerelease,
            allow_git_overwrite=opts.allow_git_overwrite,
        )
    except UpdateError as exc:
        raise HTTPException(400, str(exc)) from exc

    if result.restart_mode == "auto" and os.getenv("CE_DISABLE_AUTO_EXIT") != "1":
        asyncio.create_task(_delayed_managed_restart(request.app.state.storage.db_path))

    return result.model_dump()


# --- Notebooks (Grounded Knowledge Notebooks) ---


@app.get("/api/notebooks")
async def list_notebooks(request: Request):
    _check_auth(request)
    return [n.model_dump() for n in request.app.state.storage.list_notebooks()]


@app.post("/api/notebooks")
async def create_notebook(body: CreateNotebookBody, request: Request):
    _check_auth(request)
    rec = request.app.state.storage.create_notebook(
        body.title,
        description=body.description,
        instructions=body.instructions,
    )
    return rec.model_dump()


@app.get("/api/notebooks/{notebook_id}")
async def get_notebook(notebook_id: str, request: Request):
    _check_auth(request)
    storage: Storage = request.app.state.storage
    nb = storage.get_notebook(notebook_id)
    if not nb:
        raise HTTPException(404, "找不到该笔记本")
    sources = storage.list_notebook_sources(notebook_id)
    notes = storage.list_notebook_notes(notebook_id)
    sessions = storage.list_sessions(limit=50, notebook_id=notebook_id)
    return {
        "notebook": nb.model_dump(),
        "sources": [
            {
                **s.model_dump(exclude={"content"}),
                "preview": s.content[:260],
            }
            for s in sources
        ],
        "notes": [nt.model_dump() for nt in notes],
        "sessions": [se.model_dump() for se in sessions],
    }


@app.patch("/api/notebooks/{notebook_id}")
async def update_notebook(notebook_id: str, body: UpdateNotebookBody, request: Request):
    _check_auth(request)
    updated = request.app.state.storage.update_notebook(
        notebook_id,
        title=body.title,
        description=body.description,
        instructions=body.instructions,
    )
    if not updated:
        raise HTTPException(404, "找不到该笔记本")
    return updated.model_dump()


@app.delete("/api/notebooks/{notebook_id}")
async def delete_notebook(notebook_id: str, request: Request):
    _check_auth(request)
    deleted = request.app.state.storage.delete_notebook(notebook_id, purge_disk=True)
    if not deleted:
        raise HTTPException(404, "找不到该笔记本")
    return {"deleted": True}


@app.post("/api/notebooks/{notebook_id}/sources/text")
async def add_notebook_text_source(notebook_id: str, body: CreateNotebookTextSourceBody, request: Request):
    _check_auth(request)
    storage: Storage = request.app.state.storage
    if not storage.get_notebook(notebook_id):
        raise HTTPException(404, "找不到该笔记本")
    src = storage.add_notebook_source(
        notebook_id,
        title=body.title,
        content=body.content,
        kind="text",
        ext=".txt",
        summary=f"文本片段 · {len(body.content.strip())} 字",
    )
    return {**src.model_dump(exclude={"content"}), "preview": src.content[:260]}


@app.post("/api/notebooks/{notebook_id}/sources/upload")
async def upload_notebook_source(notebook_id: str, request: Request):
    _check_auth(request)
    raw_name = request.headers.get("x-ce-filename") or "未命名文档"
    filename = unquote(raw_name)

    content_len = request.headers.get("content-length")
    if content_len and content_len.isdigit() and int(content_len) > MAX_DOCUMENT_BYTES:
        raise HTTPException(413, f"文件过大，单文件上限为 {MAX_DOCUMENT_BYTES // (1024 * 1024)} MB。")

    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > MAX_DOCUMENT_BYTES:
            raise HTTPException(413, f"文件过大，单文件上限为 {MAX_DOCUMENT_BYTES // (1024 * 1024)} MB。")

    try:
        src = request.app.state.harness.add_notebook_file_source(notebook_id, filename, bytes(buf))
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {**src.model_dump(exclude={"content"}), "preview": src.content[:260]}


@app.post("/api/notebooks/{notebook_id}/sources/workspace")
async def add_notebook_workspace_source(
    notebook_id: str,
    body: AttachWorkspaceFileBody,
    request: Request,
):
    _check_auth(request)
    try:
        src = request.app.state.harness.add_notebook_workspace_source(
            notebook_id,
            body.path,
            workspace_dir=body.workspace_dir,
        )
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {**src.model_dump(exclude={"content"}), "preview": src.content[:260]}


@app.get("/api/notebooks/{notebook_id}/sources/{source_id}")
async def get_notebook_source(notebook_id: str, source_id: str, request: Request):
    _check_auth(request)
    src = request.app.state.storage.get_notebook_source(source_id)
    if not src or src.notebook_id != notebook_id:
        raise HTTPException(404, "找不到该资料来源")
    return src.model_dump()


@app.patch("/api/notebooks/{notebook_id}/sources/{source_id}")
async def update_notebook_source(
    notebook_id: str,
    source_id: str,
    body: UpdateNotebookSourceBody,
    request: Request,
):
    _check_auth(request)
    storage: Storage = request.app.state.storage
    existing = storage.get_notebook_source(source_id)
    if not existing or existing.notebook_id != notebook_id:
        raise HTTPException(404, "找不到该资料来源")
    updated = storage.update_notebook_source(
        source_id,
        title=body.title,
        enabled=body.enabled,
        content=body.content,
    )
    return {**updated.model_dump(exclude={"content"}), "preview": updated.content[:260]}


@app.delete("/api/notebooks/{notebook_id}/sources/{source_id}")
async def delete_notebook_source(notebook_id: str, source_id: str, request: Request):
    _check_auth(request)
    storage: Storage = request.app.state.storage
    existing = storage.get_notebook_source(source_id)
    if not existing or existing.notebook_id != notebook_id:
        raise HTTPException(404, "找不到该资料来源")
    storage.delete_notebook_source(source_id)
    return {"deleted": True}


@app.post("/api/notebooks/{notebook_id}/notes")
async def create_notebook_note(notebook_id: str, body: CreateNotebookNoteBody, request: Request):
    _check_auth(request)
    storage: Storage = request.app.state.storage
    if not storage.get_notebook(notebook_id):
        raise HTTPException(404, "找不到该笔记本")
    note = storage.create_notebook_note(
        notebook_id,
        title=body.title,
        content=body.content,
        kind=body.kind,
        pinned=body.pinned,
        source_message_id=body.source_message_id,
    )
    return note.model_dump()


@app.patch("/api/notebooks/{notebook_id}/notes/{note_id}")
async def update_notebook_note(
    notebook_id: str,
    note_id: str,
    body: UpdateNotebookNoteBody,
    request: Request,
):
    _check_auth(request)
    storage: Storage = request.app.state.storage
    existing = storage.get_notebook_note(note_id)
    if not existing or existing.notebook_id != notebook_id:
        raise HTTPException(404, "找不到该笔记")
    updated = storage.update_notebook_note(
        note_id,
        title=body.title,
        content=body.content,
        pinned=body.pinned,
    )
    return updated.model_dump()


@app.delete("/api/notebooks/{notebook_id}/notes/{note_id}")
async def delete_notebook_note(notebook_id: str, note_id: str, request: Request):
    _check_auth(request)
    storage: Storage = request.app.state.storage
    existing = storage.get_notebook_note(note_id)
    if not existing or existing.notebook_id != notebook_id:
        raise HTTPException(404, "找不到该笔记")
    storage.delete_notebook_note(note_id)
    return {"deleted": True}


@app.post("/api/notebooks/{notebook_id}/notes/{note_id}/promote")
async def promote_notebook_note(notebook_id: str, note_id: str, request: Request):
    _check_auth(request)
    try:
        src = request.app.state.harness.promote_note_to_source(notebook_id, note_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {**src.model_dump(exclude={"content"}), "preview": src.content[:260]}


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

    ext = target.suffix.lower()
    if ext in LEGACY_OFFICE_HINTS or is_office_document(target) or is_image_file(target) or is_tabular_file(target):
        try:
            parsed = parse_file_path(target)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {
            "path": rel,
            "kind": parsed.kind,
            "ext": parsed.ext,
            "mime_type": parsed.mime_type,
            "size_bytes": parsed.size_bytes,
            "summary": parsed.summary,
            "warnings": parsed.warnings,
            "meta": parsed.meta,
            "content": parsed.text[:80_000],
            "truncated": parsed.truncated or len(parsed.text) > 80_000,
            "image_data_url": parsed.image_data_url(),
            "attachable": True,
        }

    text = target.read_text(encoding="utf-8", errors="replace")
    return {
        "path": rel,
        "kind": "text",
        "ext": ext,
        "mime_type": "text/markdown" if ext in (".md", ".markdown") else "text/plain",
        "size_bytes": target.stat().st_size,
        "summary": "",
        "warnings": [],
        "meta": {},
        "content": text[:80_000],
        "truncated": len(text) > 80_000,
        "image_data_url": None,
        "attachable": True,
    }


# --- Multimodal Attachments (Upload / Workspace / Preview) ---


@app.post("/api/attachments/parse")
async def parse_uploaded_attachment(request: Request):
    _check_auth(request)
    raw_name = request.headers.get("x-ce-filename") or "未命名文件"
    filename = unquote(raw_name)

    content_len = request.headers.get("content-length")
    if content_len and content_len.isdigit() and int(content_len) > MAX_DOCUMENT_BYTES:
        raise HTTPException(
            413,
            f"文件过大，单文件上限为 {MAX_DOCUMENT_BYTES // (1024 * 1024)} MB。",
        )

    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > MAX_DOCUMENT_BYTES:
            raise HTTPException(
                413,
                f"文件过大，单文件上限为 {MAX_DOCUMENT_BYTES // (1024 * 1024)} MB。",
            )

    try:
        stored = request.app.state.harness.parse_and_store_upload(filename, bytes(buf))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return stored.to_public_dict(include_image_data_url=True)


@app.post("/api/attachments/from-text")
async def create_text_attachment(body: CreateTextAttachmentBody, request: Request):
    """Store already-extracted text (e.g., local OCR output) as a chat text attachment without re-running OCR."""
    _check_auth(request)
    stored = request.app.state.harness.store_ocr_text_as_attachment(
        body.filename,
        body.text,
        summary=body.summary,
        meta=body.meta,
    )
    return stored.to_public_dict()


@app.post("/api/attachments/from-workspace")
async def attach_workspace_file(body: AttachWorkspaceFileBody, request: Request):
    _check_auth(request)
    try:
        stored = request.app.state.harness.attach_workspace_file(
            body.path,
            workspace_dir=body.workspace_dir,
        )
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return stored.to_public_dict(include_image_data_url=True)


@app.get("/api/attachments/{attachment_id}")
async def get_attachment_preview(attachment_id: str, request: Request):
    _check_auth(request)
    stored = request.app.state.harness.get_attachment(attachment_id)
    if not stored:
        raise HTTPException(404, "该附件预览已过期或不存在")
    return stored.to_public_dict(include_text=True, include_image_data_url=True)


@app.delete("/api/attachments/{attachment_id}")
async def delete_attachment(attachment_id: str, request: Request):
    _check_auth(request)
    deleted = request.app.state.harness.delete_attachment(attachment_id)
    return {"deleted": deleted}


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
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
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
        title_is_auto="title" not in body.model_fields_set,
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
            "compactions": [],
        }
    sess = request.app.state.storage.get_session(session_id)
    if not sess:
        raise HTTPException(404, "找不到该对话")
    return {
        "session": sess.model_dump(),
        "messages": [m.model_dump() for m in request.app.state.storage.list_messages(session_id)],
        "compactions": harness.list_session_compactions(session_id),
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
    restored_attachments: list[dict] = []
    if msgs[-1].role == "assistant":
        removed_ids.append(msgs[-1].id)
        msgs = msgs[:-1]
    if msgs and msgs[-1].role == "user":
        last_user_content = msgs[-1].content
        for att_meta in (msgs[-1].metadata or {}).get("attachments") or []:
            att_id = att_meta.get("id") if isinstance(att_meta, dict) else None
            if att_id and (cached := harness.get_attachment(att_id)):
                restored_attachments.append(cached.to_public_dict(include_image_data_url=True))
        removed_ids.append(msgs[-1].id)
    for mid in removed_ids:
        if is_eph:
            harness.ephemeral.delete_message(session_id, mid)
        else:
            request.app.state.storage.delete_message(mid)
    return {
        "rewound": len(removed_ids),
        "user_content": last_user_content,
        "attachments": restored_attachments,
    }


@app.post("/api/sessions/{session_id}/compact")
async def compact_session(session_id: str, request: Request, body: CompactSessionBody | None = None):
    _check_auth(request)
    opts = body or CompactSessionBody()
    try:
        return await request.app.state.harness.compact_session(
            session_id,
            keep_tail=opts.keep_tail,
            model=opts.model,
            num_ctx=opts.num_ctx,
            trigger_mode="manual",
        )
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/sessions/{session_id}/compactions")
async def list_session_compactions(session_id: str, request: Request, only_active: bool = False):
    _check_auth(request)
    return request.app.state.harness.list_session_compactions(session_id, only_active=only_active)


@app.post("/api/sessions/{session_id}/compactions/{compaction_id}/regenerate")
async def regenerate_session_compaction(
    session_id: str,
    compaction_id: str,
    request: Request,
    body: CompactSessionBody | None = None,
):
    _check_auth(request)
    opts = body or CompactSessionBody()
    try:
        return await request.app.state.harness.regenerate_compaction(
            session_id,
            compaction_id,
            model=opts.model,
            num_ctx=opts.num_ctx,
        )
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except CompactionStaleError as exc:
        raise HTTPException(409, str(exc)) from exc
    except (ValueError, RuntimeError, ConnectionError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/sessions/{session_id}/compactions/{compaction_id}/revert")
async def revert_session_compaction(session_id: str, compaction_id: str, request: Request):
    _check_auth(request)
    try:
        return request.app.state.harness.revert_compaction(session_id, compaction_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.delete("/api/sessions/{session_id}/compactions/{compaction_id}")
async def delete_session_compaction(session_id: str, compaction_id: str, request: Request):
    _check_auth(request)
    try:
        return request.app.state.harness.delete_compaction(session_id, compaction_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.patch("/api/sessions/{session_id}/messages/{message_id}")
async def edit_session_message(
    session_id: str,
    message_id: str,
    body: UpdateMessageBody,
    request: Request,
):
    _check_auth(request)
    try:
        return request.app.state.harness.edit_session_message(session_id, message_id, body.content)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/sessions/{session_id}/messages/{message_id}")
async def delete_session_message(session_id: str, message_id: str, request: Request):
    _check_auth(request)
    try:
        return request.app.state.harness.delete_session_message(session_id, message_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/sessions/{session_id}/messages/{message_id}/rewind")
async def rewind_session_to_message(
    session_id: str,
    message_id: str,
    request: Request,
    body: RewindToMessageBody | None = None,
):
    _check_auth(request)
    opts = body or RewindToMessageBody()
    try:
        return request.app.state.harness.rewind_session(session_id, message_id, inclusive=opts.inclusive)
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


@app.get("/api/memories/stats")
async def get_memory_stats(request: Request):
    _check_auth(request)
    return request.app.state.harness.get_memory_stats()


@app.patch("/api/memories/settings")
async def update_memory_settings(body: MemorySettingsBody, request: Request):
    _check_auth(request)
    try:
        return request.app.state.harness.set_memory_capacity(body.capacity)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/memories/organize")
async def organize_memories(request: Request):
    _check_auth(request)
    return request.app.state.harness.organize_memories()


@app.post("/api/memories/merge")
async def merge_memories(body: MergeMemoriesBody, request: Request):
    _check_auth(request)
    try:
        return request.app.state.harness.merge_memories(
            body.keep_id,
            body.remove_ids,
            merged_content=body.merged_content,
            confirmed=body.confirmed,
            versions=body.versions,
        )
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(409, "合并遇到存储错误，请检查备份后刷新核对。") from exc
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/memories/extract-status/{message_id}")
async def get_memory_extract_status(message_id: str, request: Request):
    _check_auth(request)
    st = request.app.state.harness.get_extraction_status(message_id)
    if not st:
        raise HTTPException(404, "暂无该消息的后台提炼状态")
    return st


@app.post("/api/memories")
async def create_memory(body: CreateMemoryBody, request: Request):
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    if harness.is_ephemeral_session(body.source_session_id):
        raise HTTPException(400, "临时对话禁止写入长期记忆。")
    clean_content = body.content.strip()
    max_chars = harness.memory_config.max_memory_chars
    if len(clean_content) > max_chars:
        raise HTTPException(400, f"单条长期记忆请控制在 {max_chars} 字以内（当前 {len(clean_content)} 字）。")
    stats = harness.get_memory_stats()
    if not stats["can_add"]:
        raise HTTPException(
            400,
            f"长期记忆已达容量上限（{stats['used']}/{stats['limit']}），暂停新增。请先整理记忆或调高容量上限。",
        )
    try:
        rec = request.app.state.storage.create_memory(
            clean_content,
            category=body.category,
            scope=body.scope,
            source_session_id=body.source_session_id,
            source_message_id=body.source_message_id,
            source_note=body.source_note,
            origin="manual",
            protected=True, config=harness.memory_config,
        )
    except MemoryCapacityError as exc:
        raise HTTPException(409, str(exc)) from exc
    return rec.model_dump()


@app.patch("/api/memories/{memory_id}")
async def update_memory(memory_id: str, body: UpdateMemoryBody, request: Request):
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    if body.content is not None and len(body.content.strip()) > harness.memory_config.max_memory_chars:
        raise HTTPException(
            400,
            f"单条长期记忆请控制在 {harness.memory_config.max_memory_chars} 字以内。",
        )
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
    try:
        deleted = await asyncio.to_thread(request.app.state.storage.delete_memory, memory_id, purge_disk=True)
    except (sqlite3.Error, OSError, ValueError) as exc:
        raise HTTPException(409, "未完成彻底删除，请检查本机数据库和升级备份是否可用后重试。") from exc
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
        debounce_ms=body.debounce_ms,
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


# --- Full-Text Search (Zero-GPU Chinese & English) ---


@app.get("/api/search")
async def full_text_search(
    request: Request,
    q: str = "",
    scope: SearchScope = "all",
    sort: SearchSort = "relevance",
    limit: int = 50,
    offset: int = 0,
):
    _check_auth(request)
    return await asyncio.to_thread(
        search_all,
        request.app.state.storage,
        q,
        scope=scope,
        sort=sort,
        limit=max(1, min(limit, 200)),
        offset=max(0, int(offset)),
    )


# --- Personal Data Backup, Export & Safe Restore / Migration ---


def _download_headers(filename: str) -> dict[str, str]:
    clean_name = re.sub(r"[\r\n\x00]+", "_", str(filename or "ecphory-export"))
    safe_suffix = re.sub(r"[^.A-Za-z0-9_-]", "", Path(clean_name).suffix)[:12] or ".bin"
    ascii_fallback = "ecphory-export" + safe_suffix
    encoded = quote(clean_name, safe="")
    return {
        "Content-Disposition": f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{encoded}',
        "Cache-Control": "no-store",
    }


@app.get("/api/data/export/session/{session_id}")
async def export_single_session_data(session_id: str, request: Request):
    _check_auth(request)
    try:
        payload = await asyncio.to_thread(export_session_payload, request.app.state.storage, session_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    title = (payload["session"].get("title") or "对话").replace("/", "_").replace("\\", "_")[:40]
    return Response(
        content=data,
        media_type="application/json; charset=utf-8",
        headers=_download_headers(f"ecphory-chat-{title}.json"),
    )


@app.get("/api/data/export/sessions")
async def export_all_sessions_data(request: Request):
    _check_auth(request)
    payload = await asyncio.to_thread(export_all_sessions_payload, request.app.state.storage)
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    return Response(
        content=data,
        media_type="application/json; charset=utf-8",
        headers=_download_headers("ecphory-all-chats-personal.json"),
    )


@app.get("/api/data/export/memories")
async def export_memories_data(request: Request):
    _check_auth(request)
    payload = await asyncio.to_thread(export_memories_payload, request.app.state.storage)
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    return Response(
        content=data,
        media_type="application/json; charset=utf-8",
        headers=_download_headers("ecphory-memories-personal.json"),
    )


@app.get("/api/data/export/notebooks")
async def export_notebooks_data(request: Request, notebook_id: str | None = None):
    _check_auth(request)
    try:
        payload = await asyncio.to_thread(
            export_notebooks_payload,
            request.app.state.storage,
            notebook_id,
        )
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    name = f"ecphory-notebook-{notebook_id}-personal.json" if notebook_id else "ecphory-notebooks-personal.json"
    return Response(
        content=data,
        media_type="application/json; charset=utf-8",
        headers=_download_headers(name),
    )


@app.get("/api/data/backup")
async def download_full_personal_backup(request: Request):
    _check_auth(request)
    gate: RestoreGate = request.app.state.restore_gate
    if gate.restoring:
        raise HTTPException(409, "正在恢复数据，请等待恢复完成后再导出备份。")
    try:
        filename, zip_bytes, _ = await asyncio.to_thread(
            create_personal_backup_zip,
            request.app.state.storage,
        )
    except BackupError as exc:
        raise HTTPException(400, str(exc)) from exc
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers=_download_headers(filename),
    )


@app.post("/api/data/restore")
async def restore_personal_backup(request: Request, confirmed: bool = False):
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    gate: RestoreGate = request.app.state.restore_gate
    if harness.safe_mode:
        raise HTTPException(400, "安全隔离模式仅用于临时演示，禁止导入个人备份数据。请使用普通版（启动助手.cmd）执行恢复。")

    content_len = request.headers.get("content-length")
    if content_len and content_len.isdigit() and int(content_len) > MAX_RESTORE_ZIP_BYTES:
        raise HTTPException(413, f"备份包过大，上限为 {MAX_RESTORE_ZIP_BYTES // (1024 * 1024)} MB。")

    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > MAX_RESTORE_ZIP_BYTES:
            raise HTTPException(413, f"备份包过大，上限为 {MAX_RESTORE_ZIP_BYTES // (1024 * 1024)} MB。")
    raw_zip = bytes(buf)

    if not confirmed:
        if gate.restoring:
            raise HTTPException(409, "当前正在执行另一项数据恢复，请稍候。")
        try:
            return await asyncio.to_thread(
                restore_personal_backup_zip,
                request.app.state.storage,
                raw_zip,
                confirmed=False,
            )
        except BackupError as exc:
            raise HTTPException(400, str(exc)) from exc

    # Confirmed restore: engage application-level restore lock & drain all concurrent writers (Issue 8)!
    if gate._restore_lock.locked() or gate.restoring:
        raise HTTPException(409, "正在执行个人数据恢复，请勿重复提交。")

    async with gate._restore_lock:
        gate.restoring = True
        try:
            # Cancel active chat streams, background extraction/compaction, and OCR jobs
            for rid in list(harness._active_runs.keys()):
                harness.cancel_run(rid)
            harness._preempt_background_extraction()
            ocr_mgr = getattr(request.app.state, "ocr_jobs", None)
            if ocr_mgr is not None:
                for jid in list(ocr_mgr._jobs.keys()):
                    ocr_mgr.cancel_job(jid)

            # Wait for any in-flight write HTTP requests to finish cleanly before replacing SQLite
            try:
                await gate.wait_writes_drained(timeout_s=10.0)
            except TimeoutError as exc:
                raise HTTPException(409, "仍有其他写入或长任务尚未结束，已中止本次恢复，请稍后重试。") from exc

            async with harness._lock:
                try:
                    result = await asyncio.to_thread(
                        restore_personal_backup_zip,
                        request.app.state.storage,
                        raw_zip,
                        confirmed=True,
                    )
                except BackupError as exc:
                    raise HTTPException(400, str(exc)) from exc
                # Flush all stale in-memory caches, ephemeral sessions, attachments & reset workspace!
                harness.reset_runtime_caches_after_restore()
            return result
        finally:
            gate.restoring = False


# --- Office Document Generation & Export (.docx / .xlsx / .pdf / .csv / .md / .txt) ---


@app.post("/api/export/document")
async def export_custom_document(body: ExportDocumentBody, request: Request):
    _check_auth(request)
    sheets = [SheetData(name=s.name, headers=s.headers, rows=s.rows) for s in body.sheets] or None
    try:
        filename, mime, raw = await asyncio.to_thread(
            export_document_bytes,
            body.format,
            title=body.title,
            markdown_content=body.content,
            sheets=sheets,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return Response(content=raw, media_type=mime, headers=_download_headers(filename))


@app.get("/api/sessions/{session_id}/export")
async def export_session_document(session_id: str, request: Request, fmt: ExportFormat = "docx"):
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    if harness.is_ephemeral_session(session_id):
        sess = harness.ephemeral.get(session_id)
        if not sess:
            raise HTTPException(404, "临时会话不存在")
        msgs = harness.ephemeral.list_messages(session_id)
        comps = []
    else:
        sess = request.app.state.storage.get_session(session_id)
        if not sess:
            raise HTTPException(404, "找不到该对话")
        msgs = request.app.state.storage.list_messages(session_id)
        comps = request.app.state.storage.list_compactions(session_id, only_active=True)
    md = format_session_as_markdown(sess.title, msgs, comps)
    filename, mime, raw = await asyncio.to_thread(
        export_document_bytes,
        fmt,
        title=sess.title or "对话记录",
        markdown_content=md,
    )
    return Response(content=raw, media_type=mime, headers=_download_headers(filename))


@app.get("/api/notebooks/{notebook_id}/export")
async def export_notebook_document(
    notebook_id: str,
    request: Request,
    fmt: ExportFormat = "docx",
    note_id: str | None = None,
):
    _check_auth(request)
    storage: Storage = request.app.state.storage
    nb = storage.get_notebook(notebook_id)
    if not nb:
        raise HTTPException(404, "找不到该笔记本")
    if note_id:
        note = storage.get_notebook_note(note_id)
        if not note or note.notebook_id != notebook_id:
            raise HTTPException(404, "找不到该笔记")
        title = note.title
        md = f"# {note.title}\n\n{note.content}"
    else:
        notes = storage.list_notebook_notes(notebook_id)
        sources = storage.list_notebook_sources(notebook_id)
        title = nb.title
        md = format_notebook_as_markdown(nb, notes, sources)
    filename, mime, raw = await asyncio.to_thread(
        export_document_bytes,
        fmt,
        title=title,
        markdown_content=md,
    )
    return Response(content=raw, media_type=mime, headers=_download_headers(filename))


# --- Local CPU OCR & Scanned PDF Support ---


@app.get("/api/ocr/status")
async def get_ocr_status(request: Request, refresh: bool = False):
    _check_auth(request)
    prov = get_default_ocr_provider()
    if hasattr(prov, "get_status"):
        return await asyncio.to_thread(prov.get_status, force_refresh=refresh) if "force_refresh" in prov.get_status.__code__.co_varnames else await asyncio.to_thread(prov.get_status)
    return {"available": False, "message": "本地 OCR 暂不可用"}


@app.post("/api/ocr/image")
async def run_ocr_on_image(
    request: Request,
    language: str | None = None,
    attach_to_chat: bool = False,
    notebook_id: str | None = None,
):
    _check_auth(request)
    filename = unquote(request.headers.get("x-ce-filename") or "图片.png")
    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > MAX_OCR_IMAGE_BYTES:
            raise HTTPException(413, f"图片过大，OCR 上限为 {MAX_OCR_IMAGE_BYTES // (1024 * 1024)} MB。")

    try:
        res = await asyncio.to_thread(ocr_image_bytes, bytes(buf), filename, language=language)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc

    if attach_to_chat and res.get("text"):
        att = request.app.state.harness.store_ocr_text_as_attachment(
            filename, res["text"], summary=res["summary"], meta={"ocr": True, "language": res["language"]}
        )
        res["attachment"] = att.to_public_dict()
    if notebook_id and res.get("text"):
        nb = request.app.state.storage.get_notebook(notebook_id)
        if nb:
            src = request.app.state.storage.add_notebook_source(
                notebook_id,
                title=f"{Path(filename).stem}（OCR）",
                content=res["text"],
                kind="document",
                ext=".txt",
                summary=res["summary"],
                warnings=[res["notice"]],
                meta={"ocr": True, "language": res["language"]},
            )
            res["notebook_source"] = {**src.model_dump(exclude={"content"}), "preview": src.content[:260]}
    return res


@app.post("/api/ocr/pdf")
async def run_ocr_on_pdf(
    request: Request,
    pages: str | None = None,
    language: str | None = None,
    attach_to_chat: bool = False,
    notebook_id: str | None = None,
):
    _check_auth(request)
    filename = unquote(request.headers.get("x-ce-filename") or "扫描文档.pdf")
    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > MAX_OCR_PDF_BYTES:
            raise HTTPException(413, f"PDF 过大，OCR 上限为 {MAX_OCR_PDF_BYTES // (1024 * 1024)} MB。")

    try:
        res = await asyncio.to_thread(
            ocr_pdf_bytes,
            bytes(buf),
            filename,
            page_spec=pages,
            language=language,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except InterruptedError as exc:
        raise HTTPException(499, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc

    if attach_to_chat and res.get("text"):
        att = request.app.state.harness.store_ocr_text_as_attachment(
            filename, res["text"], summary=res["summary"], meta={"ocr": True, "pages": res["processed_pages"]}
        )
        res["attachment"] = att.to_public_dict()
    if notebook_id and res.get("text"):
        nb = request.app.state.storage.get_notebook(notebook_id)
        if nb:
            src = request.app.state.storage.add_notebook_source(
                notebook_id,
                title=f"{Path(filename).stem}（OCR）",
                content=res["text"],
                kind="document",
                ext=".pdf",
                summary=res["summary"],
                warnings=[res["notice"], *(res.get("warnings") or [])],
                meta={"ocr": True, "processed_pages": res["processed_pages"]},
            )
            res["notebook_source"] = {**src.model_dump(exclude={"content"}), "preview": src.content[:260]}
    return res


@app.post("/api/ocr/pdf/start")
async def start_ocr_pdf_job(
    request: Request,
    pages: str | None = None,
    language: str | None = None,
    attach_to_chat: bool = False,
    notebook_id: str | None = None,
):
    """Start a background local OCR job with live progress polling & cancellation."""
    _check_auth(request)
    filename = unquote(request.headers.get("x-ce-filename") or "扫描文档.pdf")
    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > MAX_OCR_PDF_BYTES:
            raise HTTPException(413, f"PDF 过大，OCR 上限为 {MAX_OCR_PDF_BYTES // (1024 * 1024)} MB。")

    mgr: OcrJobManager = request.app.state.ocr_jobs
    job = mgr.create_job(filename)
    raw_pdf = bytes(buf)
    harness: AgentHarness = request.app.state.harness
    storage: Storage = request.app.state.storage

    async def _worker() -> None:
        def _on_prog(info: dict) -> None:
            job.stage = str(info.get("stage") or "recognizing")
            job.done = int(info.get("done") or 0)
            job.total = int(info.get("total") or 0)
            job.current_page = int(info.get("current_page") or 0)

        try:
            res = await asyncio.to_thread(
                ocr_pdf_bytes,
                raw_pdf,
                filename,
                page_spec=pages,
                language=language,
                cancel_event=job.cancel_event,
                on_progress=_on_prog,
            )
            if job.cancel_event.is_set():
                job.status = "cancelled"
                return
            if attach_to_chat and res.get("text"):
                att = harness.store_ocr_text_as_attachment(filename, res["text"], summary=res["summary"])
                res["attachment"] = att.to_public_dict()
            if notebook_id and res.get("text"):
                nb = storage.get_notebook(notebook_id)
                if nb:
                    src = storage.add_notebook_source(
                        notebook_id,
                        title=f"{Path(filename).stem}（OCR）",
                        content=res["text"],
                        kind="document",
                        ext=".pdf",
                        summary=res["summary"],
                        warnings=[res["notice"]],
                        meta={"ocr": True},
                    )
                    res["notebook_source"] = {**src.model_dump(exclude={"content"}), "preview": src.content[:260]}
            job.result = res
            job.status = "completed"
        except InterruptedError:
            job.status = "cancelled"
        except Exception as exc:
            job.error = str(exc)
            job.status = "error"

    asyncio.create_task(_worker())
    return job.to_public_dict()


@app.get("/api/ocr/jobs/{job_id}")
async def get_ocr_job(job_id: str, request: Request):
    _check_auth(request)
    job = request.app.state.ocr_jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "找不到该 OCR 任务")
    return job.to_public_dict()


@app.post("/api/ocr/jobs/{job_id}/cancel")
async def cancel_ocr_job(job_id: str, request: Request):
    _check_auth(request)
    ok = request.app.state.ocr_jobs.cancel_job(job_id)
    if not ok:
        raise HTTPException(404, "找不到该 OCR 任务")
    return {"job_id": job_id, "cancelled": True}


@app.post("/api/ocr/attachment/{attachment_id}")
async def ocr_existing_attachment(
    attachment_id: str,
    request: Request,
    pages: str | None = None,
    language: str | None = None,
    attach_to_chat: bool = True,
    notebook_id: str | None = None,
):
    """Run local OCR directly on an already uploaded/attached image or scanned PDF."""
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    rec = harness.get_attachment(attachment_id)
    if not rec:
        raise HTTPException(404, "找不到该附件或附件已过期")
    if not rec.raw_bytes:
        raise HTTPException(400, "该附件不包含原始图像或 PDF 数据，请重新上传后再识别。")
    try:
        if rec.doc.kind == "image":
            res = await asyncio.to_thread(ocr_image_bytes, rec.raw_bytes, rec.doc.filename, language=language)
        elif rec.doc.ext == ".pdf":
            res = await asyncio.to_thread(
                ocr_pdf_bytes,
                rec.raw_bytes,
                rec.doc.filename,
                page_spec=pages,
                language=language,
            )
        else:
            raise HTTPException(400, "仅支持对图片或 PDF 附件执行本地 OCR。")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc

    if attach_to_chat and res.get("text"):
        att = harness.store_ocr_text_as_attachment(rec.doc.filename, res["text"], summary=res["summary"])
        res["attachment"] = att.to_public_dict()
    if notebook_id and res.get("text"):
        nb = request.app.state.storage.get_notebook(notebook_id)
        if nb:
            src = request.app.state.storage.add_notebook_source(
                notebook_id,
                title=f"{Path(rec.doc.filename).stem}（OCR）",
                content=res["text"],
                kind="document",
                ext=".txt",
                summary=res["summary"],
                warnings=[res["notice"]],
                meta={"ocr": True},
            )
            res["notebook_source"] = {**src.model_dump(exclude={"content"}), "preview": src.content[:260]}
    return res


# --- Deterministic Excel & CSV Full-Table Analysis ---


@app.post("/api/tables/analyze")
async def analyze_table_endpoint(body: TableAnalyzeBody, request: Request):
    _check_auth(request)
    harness: AgentHarness = request.app.state.harness
    raw_bytes: bytes | None = None
    filename = ""

    if body.attachment_id and body.workspace_path:
        raise HTTPException(400, "请只指定工作区路径或附件中的一项。")
    if body.attachment_id:
        att = harness.get_attachment(body.attachment_id)
        if not att:
            raise HTTPException(404, "找不到该附件或附件已过期，请重新上传。")
        if not att.raw_bytes:
            raise HTTPException(400, "该附件不包含原始表格数据。")
        raw_bytes = att.raw_bytes
        filename = att.doc.filename
    elif body.workspace_path:
        ws = harness.resolve_workspace()
        try:
            target, rel = ws.resolve_path(body.workspace_path)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not target.is_file():
            raise HTTPException(404, f"工作区文件不存在：{rel}")
        if target.stat().st_size > MAX_DOCUMENT_BYTES:
            raise HTTPException(413, f"表格文件过大（>{MAX_DOCUMENT_BYTES // (1024 * 1024)} MB）。")
        raw_bytes = target.read_bytes()
        filename = target.name
    else:
        raise HTTPException(400, "请提供 attachment_id 或 workspace_path。")

    try:
        res = await asyncio.to_thread(analyze_table_bytes, raw_bytes, filename, body.spec)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    if body.export_format in ("xlsx", "csv"):
        fname, mime, out_bytes = await asyncio.to_thread(
            export_analysis_result_bytes,
            res,
            fmt=body.export_format,
        )
        return Response(content=out_bytes, media_type=mime, headers=_download_headers(fname))

    res.pop("_full_sheet", None)
    return res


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
