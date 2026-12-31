from __future__ import annotations

import ast
import asyncio
import base64
import difflib
import json
import operator
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from christmas_eve.document_export import ExportFormat, SheetData, export_document_bytes
from christmas_eve.table_analysis import (
    AnalysisOperation,
    FilterCondition,
    TableAnalysisSpec,
    analyze_table_bytes,
)
from christmas_eve.documents import (
    LEGACY_OFFICE_HINTS,
    MAX_DOCUMENT_BYTES,
    is_binary_non_patchable,
    is_image_file,
    is_office_document,
    parse_file_path,
)

BINARY_SNAPSHOT_PREFIX = "__binary_b64__:"

MAX_TOOL_OUTPUT_CHARS = 6000
MAX_TEXT_FILE_BYTES = 512_000
IGNORED_DIR_NAMES = {".git", ".venv", "__pycache__", "node_modules", ".idea", ".vscode"}

ApprovalMode = Literal["suggest", "auto_edit", "full_auto"]
RiskLevel = Literal["read_only", "write_workspace", "destructive"]


class WorkspaceSandbox:
    """
    Codex-style workspace sandbox:
    - Hard-contains all file operations inside a single resolved root directory.
    - Prevents '../' traversal and symlink escapes.
    - Discovers AGENTS.md / INSTRUCTIONS.md project instructions automatically.
    - Records pre/post file snapshots so every file change can be undone in 1 click.
    """

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve_path(self, rel_path: str, *, allow_root: bool = False) -> tuple[Path, str]:
        raw = (rel_path or ".").strip().replace("\\", "/")
        if raw in ("", "."):
            if allow_root:
                return self.root, "."
            raise ValueError("必须提供具体文件路径，不能直接操作根目录")
        if raw.startswith("/") or re.match(r"^[a-zA-Z]:", raw):
            raise ValueError("仅允许使用工作区内的相对路径（例如 notes/纪要.md），禁止绝对路径")
        candidate = (self.root / raw).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ValueError("目标路径超出当前安全工作区范围，已拦截")
        if candidate == self.root and not allow_root:
            raise ValueError("不能直接覆写或删除工作区根目录")
        rel_clean = "." if candidate == self.root else candidate.relative_to(self.root).as_posix()
        return candidate, rel_clean

    def read_agents_instructions(self, max_chars: int = 3500) -> tuple[str | None, str]:
        for name in ("AGENTS.md", "INSTRUCTIONS.md"):
            p = self.root / name
            if p.is_file():
                try:
                    text = p.read_text(encoding="utf-8").strip()
                    if text:
                        if len(text) > max_chars:
                            text = text[:max_chars] + "\n…（工作区说明过长，已截断）"
                        return name, text
                except OSError:
                    continue
        return None, ""

    def list_tree(self, rel_dir: str = ".", max_depth: int = 2, max_entries: int = 120) -> list[dict[str, Any]]:
        base, _ = self.resolve_path(rel_dir, allow_root=True)
        if not base.exists() or not base.is_dir():
            raise ValueError(f"目录不存在：{rel_dir}")
        entries: list[dict[str, Any]] = []

        def _walk(cur: Path, depth: int) -> None:
            if len(entries) >= max_entries:
                return
            try:
                children = sorted(cur.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
            except OSError:
                return
            for child in children:
                if len(entries) >= max_entries:
                    return
                if child.name in IGNORED_DIR_NAMES:
                    continue
                resolved = child.resolve()
                if self.root not in resolved.parents:
                    continue
                rel = resolved.relative_to(self.root).as_posix()
                if child.is_dir():
                    entries.append({"path": rel + "/", "type": "dir"})
                    if depth < max_depth:
                        _walk(child, depth + 1)
                else:
                    try:
                        size = child.stat().st_size
                    except OSError:
                        size = 0
                    entries.append({"path": rel, "type": "file", "size_bytes": size})

        _walk(base, 1)
        return entries


def ensure_sample_workspace(workspace_dir: Path) -> None:
    """Seed a friendly starter workspace only when the default workspace is brand new & empty."""
    workspace_dir.mkdir(parents=True, exist_ok=True)
    if any(workspace_dir.iterdir()):
        return
    (workspace_dir / "AGENTS.md").write_text(
        "# 工作区协作规则（AGENTS.md）\n\n"
        "- 本文件夹用于存放个人笔记、会议纪要与整理后的草稿。\n"
        "- 修改任何文档前先阅读原文，尽量使用局部精确修改，不要随意删掉原有重要信息。\n"
        "- 整理会议记录时，缺失的截止日期统一标为「待确认」。\n",
        encoding="utf-8",
    )
    (workspace_dir / "示例-本周会议记录.md").write_text(
        "# 本周项目例会原始记录\n\n"
        "参会人：张明、李华、王芳\n\n"
        "讨论内容：\n"
        "1. 张明负责在下周三之前完成活动海报初稿。\n"
        "2. 李华负责联系活动场地，具体完成时间还没定。\n"
        "3. 王芳明天把活动预算表整理好发群里。\n"
        "4. 大家一致同意先做小范围 10 人试访，收集真实使用困难。\n",
        encoding="utf-8",
    )


def make_unified_diff(rel_path: str, before: str | None, after: str | None, max_lines: int = 120) -> str:
    before_lines = [] if before is None else before.splitlines(keepends=True)
    after_lines = [] if after is None else after.splitlines(keepends=True)
    diff = list(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=f"a/{rel_path}" if before is not None else "/dev/null",
            tofile=f"b/{rel_path}" if after is not None else "/dev/null",
            n=3,
        )
    )
    if not diff:
        return "（文件内容无变化）"
    if len(diff) > max_lines:
        diff = diff[:max_lines] + [f"\n…（其余 {len(diff) - max_lines} 行已省略）\n"]
    return "".join(diff)


class ToolEvent(BaseModel):
    call_id: str
    name: str
    label: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: Literal[
        "running",
        "completed",
        "denied",
        "needs_approval",
        "timeout",
        "validation_error",
        "error",
    ]
    output: str = ""
    duration_ms: int = 0
    risk_level: RiskLevel = "read_only"
    reason: str = ""
    diff_preview: str = ""
    change_id: str | None = None
    rel_path: str | None = None
    plan_steps: list[dict[str, str]] | None = None


@dataclass
class ToolRuntimeContext:
    workspace: WorkspaceSandbox
    session_id: str = ""
    run_id: str = ""
    record_change: Callable[..., str] | None = None
    get_attachment: Callable[[str], Any] | None = None
    authorized_attachments: list[Any] = field(default_factory=list)
    expired_tabular_names: list[str] = field(default_factory=list)
    search_history: Callable[..., dict[str, Any]] | None = None
    plan_steps: list[dict[str, str]] = field(default_factory=list)


@dataclass
class ToolOutcome:
    output: str
    diff_preview: str = ""
    change_id: str | None = None
    rel_path: str | None = None
    plan_steps: list[dict[str, str]] | None = None


@dataclass
class ToolPreview:
    summary: str
    diff_preview: str = ""
    rel_path: str | None = None


@dataclass(slots=True)
class ToolDefinition:
    name: str
    label: str
    description: str
    risk_level: RiskLevel
    timeout_s: float
    args_model: type[BaseModel]
    handler: Callable[[BaseModel, ToolRuntimeContext], Awaitable[ToolOutcome]]
    preview_fn: Callable[[BaseModel, ToolRuntimeContext], ToolPreview] | None = None
    default_enabled: bool = True

    @property
    def requires_approval(self) -> bool:
        return self.risk_level != "read_only"

    def needs_approval_for_mode(self, mode: ApprovalMode) -> bool:
        if self.risk_level == "read_only":
            return False
        if self.risk_level == "destructive":
            # Deleting files ALWAYS asks for human confirmation unless explicitly approved!
            return True
        # write_workspace: ask in suggest mode; auto-execute in auto_edit & full_auto.
        return mode == "suggest"

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "risk_level": self.risk_level,
            "requires_approval": self.requires_approval,
            "timeout_s": self.timeout_s,
            "default_enabled": self.default_enabled,
        }

    def to_ollama_schema(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


# --- Tool Parameter Models ---


class EmptyArgs(BaseModel):
    pass


class PlanStepItem(BaseModel):
    step: str = Field(min_length=1, max_length=160, description="步骤内容")
    status: Literal["pending", "in_progress", "completed"] = Field(
        default="pending", description="步骤状态：pending / in_progress / completed"
    )


class UpdatePlanArgs(BaseModel):
    steps: list[PlanStepItem] = Field(min_length=1, max_length=10, description="当前任务的完整步骤清单")


class ListFilesArgs(BaseModel):
    path: str = Field(default=".", max_length=200, description="相对工作区的目录路径，默认 '.'")
    max_depth: int = Field(default=2, ge=1, le=4, description="递归层级，1 到 4")


class ReadFileArgs(BaseModel):
    path: str = Field(min_length=1, max_length=200, description="相对工作区的文件路径")
    start_line: int = Field(default=1, ge=1, description="起始行号（从 1 开始）")
    end_line: int = Field(default=120, ge=1, description="结束行号（含）")


class SearchFilesArgs(BaseModel):
    query: str = Field(min_length=1, max_length=120, description="要在工作区文本文件中搜索的关键词")
    path: str = Field(default=".", max_length=200, description="相对工作区的搜索目录，默认 '.'")


class WriteFileArgs(BaseModel):
    path: str = Field(min_length=1, max_length=200, description="相对工作区的文件路径，例如 整理结果.md")
    content: str = Field(max_length=100_000, description="写入该文件的完整文本内容")


class ApplyPatchArgs(BaseModel):
    path: str = Field(min_length=1, max_length=200, description="相对工作区的已有文件路径")
    target: str = Field(min_length=1, max_length=20_000, description="文件中必须精确匹配的原文片段")
    replacement: str = Field(max_length=40_000, description="替换后的新内容")


class DeleteFileArgs(BaseModel):
    path: str = Field(min_length=1, max_length=200, description="相对工作区要删除的文件路径")


class AnalyzeTextArgs(BaseModel):
    text: str = Field(min_length=1, max_length=16000, description="需要统计字数与提取时间/待办线索的文本")


class CalculateArgs(BaseModel):
    expression: str = Field(
        min_length=1,
        max_length=200,
        description="仅包含数字与 + - * / ** () % 的算术表达式，例如 (120 + 80) * 0.85",
    )


class SaveDraftArgs(BaseModel):
    filename: str = Field(
        min_length=1,
        max_length=60,
        pattern=r"^[a-zA-Z0-9_\-\u4e00-\u9fff]+$",
        description="草稿文件名（不含后缀和路径）",
    )
    content: str = Field(min_length=1, max_length=20000, description="要保存的草稿文本")


class OfficeSheetArg(BaseModel):
    name: str = Field(default="工作表1", max_length=31, description="工作表名称")
    headers: list[str] = Field(default_factory=list, max_length=80, description="表头列名列表")
    rows: list[list[Any]] = Field(default_factory=list, max_length=5000, description="数据行列表")


class SearchHistoryArgs(BaseModel):
    query: str = Field(
        default="",
        max_length=160,
        description="要在当前会话历史原文及已持久化附件文字中检索的关键词、数字、代号或短语（mode='search' 时使用）",
    )
    mode: Literal["search", "range", "around"] = Field(
        default="search",
        description="检索模式：search（按关键词回查原文与附件文字）/ range（按消息序号区间查看，如最初几条）/ around（查看指定 message_id 前后原文）",
    )
    start_turn: int | None = Field(default=None, ge=1, description="mode='range' 时的起始消息序号（从 1 开始）")
    end_turn: int | None = Field(default=None, ge=1, description="mode='range' 时的结束消息序号（含）")
    message_id: str | None = Field(default=None, max_length=64, description="mode='around' 时的目标消息 ID")
    limit: int = Field(default=5, ge=1, le=8, description="最多返回的匹配条数")


class AnalyzeTableArgs(BaseModel):
    path: str | None = Field(default=None, max_length=200, description="工作区 Excel(.xlsx) 或 CSV/TSV 相对路径，同名时可用 ./文件名 指定工作区文件。与 attachment_id 二选一")
    attachment_id: str | None = Field(default=None, max_length=120, description="优先传入本轮或本会话已上传表格附件的唯一 attachment_id（见附件标题中的 attachment_id=\"att_...\"；仅存在唯一表格附件时可留空自动定位）")
    operation: AnalysisOperation = Field(
        default="overview",
        description="分析操作：overview(概览) / summary_stats(求和均值最值) / group_by(分类汇总与占比) / filter_sort(筛选排序) / deduplicate(去重) / null_stats(空值统计) / change_rate(变化率)",
    )
    sheet_name: str | None = Field(default=None, max_length=120, description="Excel 工作表名或 1 开始的序号，默认第 1 个工作表")
    group_by: list[str] = Field(default_factory=list, max_length=6, description="分类汇总的分组列名列表")
    metric_columns: list[str] = Field(default_factory=list, max_length=20, description="需要汇总计算的数值列名列表")
    aggregations: list[Literal["sum", "avg", "min", "max", "count"]] = Field(
        default_factory=lambda: ["sum", "avg", "count"], description="聚合方式"
    )
    filters: list[FilterCondition] = Field(default_factory=list, max_length=12, description="筛选条件列表")
    sort_by: str | None = Field(default=None, max_length=120, description="排序列名")
    sort_order: Literal["asc", "desc"] = Field(default="desc", description="asc 或 desc")
    dedup_columns: list[str] = Field(default_factory=list, max_length=20, description="去重依据列名")
    base_column: str | None = Field(default=None, max_length=120, description="变化率计算的基准列")
    compare_column: str | None = Field(default=None, max_length=120, description="变化率计算的对比列")
    label_column: str | None = Field(default=None, max_length=120, description="变化率计算的行标识列")
    limit: int = Field(default=30, ge=1, le=200, description="返回预览行数上限（实际计算始终基于全量数据）")


class CreateOfficeDocArgs(BaseModel):
    path: str = Field(
        min_length=1,
        max_length=200,
        description="相对工作区的文件路径，必须以 .docx / .xlsx / .pdf / .csv / .md / .txt 结尾，例如 会议纪要.docx",
    )
    title: str = Field(default="", max_length=120, description="文档标题（可选）")
    content: str = Field(default="", max_length=120_000, description="Markdown 格式的正文内容（用于 docx/pdf/md/txt，或含 Markdown 表格的 xlsx/csv）")
    sheets: list[OfficeSheetArg] = Field(
        default_factory=list,
        max_length=20,
        description="结构化工作表数据（用于生成多工作表 Excel .xlsx 或 .csv）",
    )


# --- Safe Calculator Helpers ---

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("指数过大，已拒绝计算")
        return _BINARY_OPS[type(node.op)](left, right)
    raise ValueError("表达式包含不允许的语法")


_DATE_HINT_RE = re.compile(
    r"(\d{4}[-/年]\d{1,2}[-/月]\d{1,2}日?|\d{1,2}月\d{1,2}日|今天|明天|后天|下周[一二三四五六日天]|本周[一二三四五六日天]|周[一二三四五六日天]|月底|年底)"
)
_TODO_HINT_RE = re.compile(r"(负责|跟进|提交|完成|确认|整理|联系|安排|修改|截止|DDL|TODO)", re.IGNORECASE)


# --- Tool Handlers ---


async def _tool_update_plan(args: UpdatePlanArgs, ctx: ToolRuntimeContext) -> ToolOutcome:
    steps = [s.model_dump() for s in args.steps]
    ctx.plan_steps = steps
    return ToolOutcome(
        output=json.dumps({"status": "plan_updated", "steps": steps}, ensure_ascii=False),
        plan_steps=steps,
    )


async def _tool_list_files(args: ListFilesArgs, ctx: ToolRuntimeContext) -> ToolOutcome:
    items = ctx.workspace.list_tree(args.path, max_depth=args.max_depth)
    return ToolOutcome(
        output=json.dumps(
            {"workspace": str(ctx.workspace.root), "count": len(items), "items": items},
            ensure_ascii=False,
        )
    )


async def _tool_read_file(args: ReadFileArgs, ctx: ToolRuntimeContext) -> ToolOutcome:
    target, rel = ctx.workspace.resolve_path(args.path)
    if not target.exists() or not target.is_file():
        raise ValueError(f"文件不存在：{rel}")

    ext = target.suffix.lower()
    if ext in LEGACY_OFFICE_HINTS or is_office_document(target) or is_image_file(target):
        parsed = parse_file_path(target)
        if parsed.kind == "image":
            return ToolOutcome(
                output=json.dumps(
                    {
                        "path": rel,
                        "kind": "image",
                        "summary": parsed.summary,
                        "meta": parsed.meta,
                        "note": "这是图片文件。若要让模型直接识别图像画面，请在预览中点「附带到对话」或直接拖入对话框（需使用支持视觉的本机模型）。",
                    },
                    ensure_ascii=False,
                ),
                rel_path=rel,
            )
        lines = parsed.text.splitlines()
        start = max(1, args.start_line)
        end = min(len(lines), max(start, args.end_line)) if lines else 0
        numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)] if end >= start and lines else []
        return ToolOutcome(
            output=json.dumps(
                {
                    "path": rel,
                    "kind": "document",
                    "summary": parsed.summary,
                    "warnings": parsed.warnings,
                    "meta": parsed.meta,
                    "total_lines": len(lines),
                    "shown_range": [start, end] if lines else [0, 0],
                    "content": "\n".join(numbered),
                },
                ensure_ascii=False,
            ),
            rel_path=rel,
        )

    if target.stat().st_size > MAX_TEXT_FILE_BYTES:
        raise ValueError(f"文件过大（>{MAX_TEXT_FILE_BYTES // 1024}KB），请分段或缩小文件后读取")
    text = target.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    start = max(1, args.start_line)
    end = min(len(lines), max(start, args.end_line))
    numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
    return ToolOutcome(
        output=json.dumps(
            {
                "path": rel,
                "total_lines": len(lines),
                "shown_range": [start, end],
                "content": "\n".join(numbered),
            },
            ensure_ascii=False,
        ),
        rel_path=rel,
    )


async def _tool_search_files(args: SearchFilesArgs, ctx: ToolRuntimeContext) -> ToolOutcome:
    base, _ = ctx.workspace.resolve_path(args.path, allow_root=True)
    if not base.exists() or not base.is_dir():
        raise ValueError(f"搜索目录不存在：{args.path}")
    needle = args.query.lower()
    hits: list[dict[str, Any]] = []
    office_scanned = 0
    for item in ctx.workspace.list_tree(args.path, max_depth=4, max_entries=200):
        if item["type"] != "file":
            continue
        fp = ctx.workspace.root / item["path"]
        size_bytes = item.get("size_bytes", 0)
        if is_image_file(fp) or fp.suffix.lower() in LEGACY_OFFICE_HINTS:
            continue
        if is_office_document(fp):
            if size_bytes > MAX_DOCUMENT_BYTES or office_scanned >= 25:
                continue
            office_scanned += 1
            try:
                text = parse_file_path(fp).text
            except Exception:
                continue
        else:
            if size_bytes > MAX_TEXT_FILE_BYTES:
                continue
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if needle in line.lower():
                hits.append({"path": item["path"], "line": lineno, "text": line.strip()[:160]})
                if len(hits) >= 40:
                    break
        if len(hits) >= 40:
            break
    return ToolOutcome(
        output=json.dumps({"query": args.query, "match_count": len(hits), "matches": hits}, ensure_ascii=False)
    )


def _preview_write_file(args: WriteFileArgs, ctx: ToolRuntimeContext) -> ToolPreview:
    target, rel = ctx.workspace.resolve_path(args.path)
    if is_binary_non_patchable(rel):
        raise ValueError("暂不支持通过纯文本工具直接覆写 Word/Excel/PPT/PDF 或图片，请改为保存为 .md / .txt / .csv 等文本文件。")
    before = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else None
    action_cn = "覆盖写入已有文件" if before is not None else "新建文件"
    diff = make_unified_diff(rel, before, args.content)
    return ToolPreview(summary=f"{action_cn}：{rel}", diff_preview=diff, rel_path=rel)


async def _tool_write_file(args: WriteFileArgs, ctx: ToolRuntimeContext) -> ToolOutcome:
    target, rel = ctx.workspace.resolve_path(args.path)
    if is_binary_non_patchable(rel):
        raise ValueError("暂不支持通过纯文本工具直接覆写 Word/Excel/PPT/PDF 或图片，请改为保存为 .md / .txt / .csv 等文本文件。")
    existed = target.is_file()
    before = target.read_text(encoding="utf-8", errors="replace") if existed else None
    diff = make_unified_diff(rel, before, args.content)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(args.content, encoding="utf-8")
    change_id = None
    if ctx.record_change:
        change_id = ctx.record_change(
            session_id=ctx.session_id,
            run_id=ctx.run_id,
            workspace_dir=str(ctx.workspace.root),
            rel_path=rel,
            action="edit" if existed else "create",
            existed_before=existed,
            before_content=before,
            after_content=args.content,
            diff_preview=diff,
        )
    return ToolOutcome(
        output=json.dumps(
            {"path": rel, "action": "edit" if existed else "create", "bytes": len(args.content.encode("utf-8")), "change_id": change_id},
            ensure_ascii=False,
        ),
        diff_preview=diff,
        change_id=change_id,
        rel_path=rel,
    )


def _preview_apply_patch(args: ApplyPatchArgs, ctx: ToolRuntimeContext) -> ToolPreview:
    target, rel = ctx.workspace.resolve_path(args.path)
    if is_binary_non_patchable(rel):
        raise ValueError("暂不支持直接对 Word/Excel/PPT/PDF 或图片执行局部文本补丁修改，请改为新建 .md 或文本文件。")
    if not target.is_file():
        raise ValueError(f"无法局部修改，文件不存在：{rel}")
    before = target.read_text(encoding="utf-8", errors="replace")
    count = before.count(args.target)
    if count == 0:
        raise ValueError(f"在 {rel} 中未找到要替换的原文片段，请先用 read_file 核对原文")
    after = before.replace(args.target, args.replacement, 1)
    diff = make_unified_diff(rel, before, after)
    return ToolPreview(summary=f"局部修改文件：{rel}（命中 {count} 处，替换第 1 处）", diff_preview=diff, rel_path=rel)


async def _tool_apply_patch(args: ApplyPatchArgs, ctx: ToolRuntimeContext) -> ToolOutcome:
    target, rel = ctx.workspace.resolve_path(args.path)
    if is_binary_non_patchable(rel):
        raise ValueError("暂不支持直接对 Word/Excel/PPT/PDF 或图片执行局部文本补丁修改，请改为新建 .md 或文本文件。")
    if not target.is_file():
        raise ValueError(f"无法局部修改，文件不存在：{rel}")
    before = target.read_text(encoding="utf-8", errors="replace")
    if args.target not in before:
        raise ValueError(f"在 {rel} 中未找到要替换的原文片段，请先用 read_file 核对原文")
    after = before.replace(args.target, args.replacement, 1)
    diff = make_unified_diff(rel, before, after)
    target.write_text(after, encoding="utf-8")
    change_id = None
    if ctx.record_change:
        change_id = ctx.record_change(
            session_id=ctx.session_id,
            run_id=ctx.run_id,
            workspace_dir=str(ctx.workspace.root),
            rel_path=rel,
            action="edit",
            existed_before=True,
            before_content=before,
            after_content=after,
            diff_preview=diff,
        )
    return ToolOutcome(
        output=json.dumps({"path": rel, "action": "patched", "change_id": change_id}, ensure_ascii=False),
        diff_preview=diff,
        change_id=change_id,
        rel_path=rel,
    )


def _preview_delete_file(args: DeleteFileArgs, ctx: ToolRuntimeContext) -> ToolPreview:
    target, rel = ctx.workspace.resolve_path(args.path)
    if not target.is_file():
        raise ValueError(f"文件不存在：{rel}")
    before = target.read_text(encoding="utf-8", errors="replace")
    diff = make_unified_diff(rel, before, None)
    return ToolPreview(summary=f"删除工作区文件：{rel}（删除后仍保留一键恢复备份）", diff_preview=diff, rel_path=rel)


async def _tool_delete_file(args: DeleteFileArgs, ctx: ToolRuntimeContext) -> ToolOutcome:
    target, rel = ctx.workspace.resolve_path(args.path)
    if not target.is_file():
        raise ValueError(f"文件不存在：{rel}")
    before = target.read_text(encoding="utf-8", errors="replace")
    diff = make_unified_diff(rel, before, None)
    target.unlink()
    change_id = None
    if ctx.record_change:
        change_id = ctx.record_change(
            session_id=ctx.session_id,
            run_id=ctx.run_id,
            workspace_dir=str(ctx.workspace.root),
            rel_path=rel,
            action="delete",
            existed_before=True,
            before_content=before,
            after_content=None,
            diff_preview=diff,
        )
    return ToolOutcome(
        output=json.dumps({"path": rel, "action": "deleted", "change_id": change_id}, ensure_ascii=False),
        diff_preview=diff,
        change_id=change_id,
        rel_path=rel,
    )


def _encode_binary_snapshot(data: bytes | None) -> str | None:
    if data is None:
        return None
    if len(data) > 12 * 1024 * 1024:
        return None
    return BINARY_SNAPSHOT_PREFIX + base64.b64encode(data).decode("ascii")


def _resolve_office_format(rel_path: str) -> ExportFormat:
    ext = Path(rel_path).suffix.lower().lstrip(".")
    if ext not in ("docx", "xlsx", "pdf", "csv", "md", "txt"):
        raise ValueError("create_office_document 仅支持生成 .docx / .xlsx / .pdf / .csv / .md / .txt 文件。")
    return ext  # type: ignore[return-value]


def _preview_create_office_document(args: CreateOfficeDocArgs, ctx: ToolRuntimeContext) -> ToolPreview:
    target, rel = ctx.workspace.resolve_path(args.path)
    fmt = _resolve_office_format(rel)
    existed = target.is_file()
    action_cn = f"覆盖已有办公文档（原文件 {target.stat().st_size} 字节，将自动保留撤销备份）" if existed else "新建办公文档"
    lines = [
        f"目标文件：{rel}（格式：.{fmt}）",
        f"标题：{args.title or Path(rel).stem}",
    ]
    if args.sheets:
        for sh in args.sheets[:5]:
            lines.append(f"- 工作表「{sh.name}」：{len(sh.headers)} 列，{len(sh.rows)} 行")
    if args.content.strip():
        snippet = args.content.strip()[:500]
        lines.append("\n正文预览：\n" + snippet + ("…" if len(args.content.strip()) > 500 else ""))
    return ToolPreview(summary=f"{action_cn}：{rel}", diff_preview="\n".join(lines), rel_path=rel)


async def _tool_create_office_document(args: CreateOfficeDocArgs, ctx: ToolRuntimeContext) -> ToolOutcome:
    target, rel = ctx.workspace.resolve_path(args.path)
    fmt = _resolve_office_format(rel)
    sheets = [SheetData(name=s.name, headers=list(s.headers), rows=[list(r) for r in s.rows]) for s in args.sheets] or None
    title = args.title.strip() or Path(rel).stem
    _, mime, raw_bytes = export_document_bytes(
        fmt,
        title=title,
        markdown_content=args.content,
        sheets=sheets,
    )
    existed = target.is_file()
    before_bytes = target.read_bytes() if existed else None
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw_bytes)
    preview_text = f"{'覆盖' if existed else '新建'} {rel}（.{fmt}，{len(raw_bytes)} 字节）"
    change_id = None
    if ctx.record_change:
        change_id = ctx.record_change(
            session_id=ctx.session_id,
            run_id=ctx.run_id,
            workspace_dir=str(ctx.workspace.root),
            rel_path=rel,
            action="edit" if existed else "create",
            existed_before=existed,
            before_content=_encode_binary_snapshot(before_bytes),
            after_content=_encode_binary_snapshot(raw_bytes),
            diff_preview=preview_text,
        )
    return ToolOutcome(
        output=json.dumps(
            {
                "path": rel,
                "format": fmt,
                "mime_type": mime,
                "action": "edit" if existed else "create",
                "bytes": len(raw_bytes),
                "change_id": change_id,
            },
            ensure_ascii=False,
        ),
        diff_preview=preview_text,
        change_id=change_id,
        rel_path=rel,
    )


def _is_tabular_att(att: Any) -> bool:
    doc = getattr(att, "doc", None)
    if not doc:
        return False
    return str(getattr(doc, "ext", "")).lower() in (".xlsx", ".csv", ".tsv")


_EXPLICIT_FILE_EXT_RE = re.compile(r"\.[a-zA-Z0-9]{2,5}$")
_PURE_VAGUE_TABLE_REF_RE = re.compile(
    r"^(?:这|那|当前|刚才|刚刚|最新|刚)?(?:一份|份|个|张)?(?:上传的|附带的|用户的|刚上传的)?(?:表格|excel|csv|tsv|文件|附件|数据表?|文档)$",
    re.IGNORECASE,
)


def _format_tabular_candidates(items: list[Any]) -> str:
    parts = []
    for idx, a in enumerate(items[:8], start=1):
        summary = getattr(a.doc, "summary", "") or ""
        detail = f"，{summary}" if summary else ""
        parts.append(f"{idx}. 「{a.doc.filename}」(attachment_id={a.id}{detail})")
    return "；".join(parts)


def _looks_like_explicit_file_ref(ref: str) -> bool:
    s = (ref or "").strip()
    if not s:
        return False
    return bool(_EXPLICIT_FILE_EXT_RE.search(s) or "/" in s or "\\" in s or s.startswith("att_"))


def _is_pure_vague_table_ref(ref: str) -> bool:
    s = re.sub(r"\s+", "", (ref or "").strip())
    if not s:
        return True
    if _looks_like_explicit_file_ref(s):
        return False
    return bool(_PURE_VAGUE_TABLE_REF_RE.fullmatch(s))


def _is_workspace_path(ref: str) -> bool:
    return "/" in ref or "\\" in ref or bool(re.match(r"^[a-zA-Z]:", ref))


def _resolve_authorized_tabular_attachment(
    ref: str | None,
    ctx: ToolRuntimeContext,
) -> Any | None:
    """
    Strictly resolve a tabular attachment ONLY from attachments authorized for this session/turn:
    1. Always prioritize exact unique attachment_id (unknown att_* -> strict deny).
    2. Pure vague deictic references ('', '这份表格', '刚刚上传的Excel') auto-select ONLY when
       exactly 1 tabular attachment exists; multiple -> ask user to choose by attachment_id.
    3. Explicit filenames: collect ALL exact matches — duplicate filenames ALWAYS raise an ambiguity
       error instead of silently picking the first; non-existent explicit filenames ALWAYS error
       instead of silently falling back to another attachment!
    """
    auth_list = list(ctx.authorized_attachments or [])
    tabular_auth = [a for a in auth_list if _is_tabular_att(a)]

    clean_ref = (ref or "").strip()
    if _is_workspace_path(clean_ref):
        raise ValueError(f"未找到附件「{clean_ref}」。工作区路径请用 path 指定，不能用同名附件代替。")
    if not auth_list and ctx.get_attachment is not None and clean_ref:
        return ctx.get_attachment(clean_ref)

    # 1. Exact unique attachment_id match inside authorized list (highest priority!)
    if clean_ref:
        for a in auth_list:
            if a.id == clean_ref:
                return a
        if clean_ref.startswith("att_") and not _EXPLICIT_FILE_EXT_RE.search(clean_ref):
            if any(clean_ref in n for n in (ctx.expired_tabular_names or [])):
                raise ValueError("该表格附件原始数据已过期，请重新上传后再分析。")
            raise ValueError(f"未授权访问附件 {clean_ref}（该附件不属于当前对话或已过期）。")

    # 2. Empty OR pure vague deictic reference (NO specific filename/extension!) -> ONLY when unique!
    if _is_pure_vague_table_ref(clean_ref):
        if len(tabular_auth) == 1:
            return tabular_auth[0]
        if len(tabular_auth) > 1:
            cands = _format_tabular_candidates(tabular_auth)
            raise ValueError(
                f"当前对话中有多份表格附件（共 {len(tabular_auth)} 份：{cands}），无法自动判断要分析哪一份。"
                "请使用唯一的 attachment_id 参数指定目标附件，或先向用户确认。"
            )
        if ctx.expired_tabular_names:
            expired = "、".join(ctx.expired_tabular_names[:4])
            raise ValueError(
                f"之前上传的表格附件（{expired}）原始数据已从内存缓存过期释放，无法执行全量计算。请告知用户重新拖入或上传该表格，严禁根据预览编造统计数字。"
            )
        return None

    # 3. Pure ordinal reference ("第一份", "第2份表格", "1") — ONLY when not an explicit filename/path!
    if not _looks_like_explicit_file_ref(clean_ref):
        cn_ord = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5}
        m_ord = re.fullmatch(r"第\s*([1-9]|[一二三四五])\s*(?:份|个|张)?(?:表格|附件|文件|excel|csv)?", clean_ref, re.IGNORECASE)
        if m_ord:
            raw_n = m_ord.group(1)
            idx = (int(raw_n) if raw_n.isdigit() else cn_ord.get(raw_n, 0)) - 1
            if 0 <= idx < len(tabular_auth):
                return tabular_auth[idx]
            raise ValueError(f"当前对话共有 {len(tabular_auth)} 份表格附件，无法定位「{clean_ref}」。")
        if clean_ref.isdigit():
            idx = int(clean_ref) - 1
            if 0 <= idx < len(tabular_auth):
                return tabular_auth[idx]
            raise ValueError(f"当前对话共有 {len(tabular_auth)} 份表格附件，序号 {clean_ref} 超出范围。")

    # 4. Only a bare filename may identify an upload. Never strip a path prefix.
    ref_low = clean_ref.lower()
    exact_matches = [a for a in tabular_auth if str(a.doc.filename or "").lower() == ref_low]
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) > 1:
        cands = _format_tabular_candidates(exact_matches)
        raise ValueError(
            f"当前对话中存在 {len(exact_matches)} 份同名表格「{clean_ref}」（{cands}），"
            "请向用户确认或使用唯一的 attachment_id 参数指定，禁止默认选取第一份。"
        )

    # 5. Explicit filename/path that did NOT match any authorized attachment -> MUST error (NEVER fall back to another file!)
    if _looks_like_explicit_file_ref(clean_ref):
        if any(
            ref_low == n.lower()
            for n in (ctx.expired_tabular_names or [])
        ):
            raise ValueError(f"附件「{clean_ref}」的原始表格数据已过期释放，请重新上传后再分析（不可根据预览估算）。")
        avail_hint = (
            f"当前对话可用的表格附件为：{_format_tabular_candidates(tabular_auth)}。"
            if tabular_auth
            else "当前对话中没有可用的表格附件。"
        )
        raise ValueError(f"未找到指定的表格文件「{clean_ref}」。{avail_hint}请核对文件名或 attachment_id，禁止擅自改用其他文件计算。")

    # 6. Partial non-extension name match (e.g. "销售明细" -> "2026销售明细.xlsx")
    partial = [a for a in tabular_auth if ref_low in str(a.doc.filename or "").lower()]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        cands = _format_tabular_candidates(partial)
        raise ValueError(f"「{clean_ref}」匹配到多份表格附件（{cands}），请使用唯一的 attachment_id 明确指定。")

    if any(ref_low in n.lower() or n.lower() in ref_low for n in (ctx.expired_tabular_names or [])):
        raise ValueError(f"附件「{clean_ref}」的原始表格数据已过期释放，请重新上传后再分析（不可根据预览估算）。")
    avail_hint = (
        f"当前对话可用的表格附件为：{_format_tabular_candidates(tabular_auth)}。"
        if tabular_auth
        else "当前对话中没有可用的表格附件。"
    )
    raise ValueError(f"未找到与「{clean_ref}」匹配的表格附件。{avail_hint}")


async def _tool_analyze_table(args: AnalyzeTableArgs, ctx: ToolRuntimeContext) -> ToolOutcome:
    raw_bytes: bytes | None = None
    filename = ""
    rel_path: str | None = None

    clean_p = (args.path or "").strip()
    ref = (args.attachment_id or "").strip()
    if ref and clean_p:
        raise ValueError("请只指定工作区路径 path 或附件 attachment_id 中的一项。")

    if clean_p:
        # A path selects exactly that workspace file, even if its basename is also
        # an upload. Path validation, size and read errors must never cause fallback.
        target, rel = ctx.workspace.resolve_path(clean_p)
        explicit_path = _is_workspace_path(clean_p)
        if target.is_file():
            duplicates = [
                a for a in (ctx.authorized_attachments or [])
                if _is_tabular_att(a) and a.doc.filename.lower() == clean_p.lower()
            ]
            if not explicit_path and duplicates:
                raise ValueError(
                    f"工作区和附件中都有「{clean_p}」。请用 ./{clean_p} 指定工作区文件，"
                    f"或用 attachment_id 指定附件。{_format_tabular_candidates(duplicates)}"
                )
            if target.stat().st_size > MAX_DOCUMENT_BYTES:
                raise ValueError(f"表格文件过大（>{MAX_DOCUMENT_BYTES // (1024 * 1024)} MB）。")
            raw_bytes = target.read_bytes()
            filename = target.name
            rel_path = rel
        elif explicit_path or target.exists():
            raise ValueError(f"工作区中未找到指定的表格文件「{clean_p}」。请核对路径，不能用同名附件代替。")
        else:
            ref = clean_p

    if raw_bytes is None:
        att = _resolve_authorized_tabular_attachment(ref or None, ctx)
        if att is None:
            raise ValueError("请提供有效的工作区表格路径 path 或已上传的表格 attachment_id。")
        if not att.raw_bytes:
            raise ValueError(f"附件「{att.doc.filename}」未缓存原始表格字节，请重新上传。")
        raw_bytes = att.raw_bytes
        filename = att.doc.filename

    spec = TableAnalysisSpec(
        operation=args.operation,
        sheet_name=args.sheet_name,
        group_by=args.group_by,
        metric_columns=args.metric_columns,
        aggregations=args.aggregations,
        filters=args.filters,
        sort_by=args.sort_by,
        sort_order=args.sort_order,
        dedup_columns=args.dedup_columns,
        base_column=args.base_column,
        compare_column=args.compare_column,
        label_column=args.label_column,
        limit=args.limit,
    )
    res = await asyncio.to_thread(analyze_table_bytes, raw_bytes, filename, spec)
    res.pop("_full_sheet", None)
    return ToolOutcome(output=json.dumps(res, ensure_ascii=False, default=str), rel_path=rel_path)


async def _tool_search_conversation_history(args: SearchHistoryArgs, ctx: ToolRuntimeContext) -> ToolOutcome:
    if ctx.search_history is None:
        raise ValueError("当前上下文暂不支持历史原文回查。")
    if args.mode == "search" and not args.query.strip():
        raise ValueError("按关键词检索（mode='search'）时必须提供 query；如需查看最早消息请使用 mode='range'。")
    if args.mode == "around" and not (args.message_id or "").strip():
        raise ValueError("mode='around' 时必须提供 message_id。")
    result = await asyncio.to_thread(
        ctx.search_history,
        query=args.query.strip(),
        mode=args.mode,
        start_turn=args.start_turn,
        end_turn=args.end_turn,
        message_id=args.message_id,
        limit=args.limit,
    )
    return ToolOutcome(output=json.dumps(result, ensure_ascii=False, default=str))


async def _tool_get_current_time(_: EmptyArgs, __: ToolRuntimeContext) -> ToolOutcome:
    now = datetime.now()
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return ToolOutcome(
        output=json.dumps(
            {
                "date": now.strftime("%Y-%m-%d"),
                "time": now.strftime("%H:%M:%S"),
                "weekday": weekdays[now.weekday()],
            },
            ensure_ascii=False,
        )
    )


async def _tool_analyze_text(args: AnalyzeTextArgs, _: ToolRuntimeContext) -> ToolOutcome:
    lines = [line.strip() for line in args.text.splitlines() if line.strip()]
    dates = list(dict.fromkeys(_DATE_HINT_RE.findall(args.text)))[:20]
    action_lines = [line for line in lines if _TODO_HINT_RE.search(line)][:15]
    return ToolOutcome(
        output=json.dumps(
            {
                "char_count": len(args.text),
                "non_empty_lines": len(lines),
                "date_mentions": dates,
                "possible_action_items": action_lines,
            },
            ensure_ascii=False,
        )
    )


async def _tool_safe_calculate(args: CalculateArgs, _: ToolRuntimeContext) -> ToolOutcome:
    tree = ast.parse(args.expression, mode="eval")
    result = _safe_eval_node(tree.body)
    formatted = int(result) if result.is_integer() else round(result, 8)
    return ToolOutcome(output=json.dumps({"expression": args.expression, "result": formatted}, ensure_ascii=False))


class ToolRegistry:
    """
    Codex-style Harness Tool Guardrail:
    - Strict whitelist per request
    - Three approval modes (suggest / auto_edit / full_auto) + real interactive pause/approve callback
    - Unified diff preview before any file mutation
    - Automatic backup snapshots for 1-click Undo
    - Pydantic input validation, call cap, timeout, cancellation, and anti-recursion protection
    """

    def __init__(self, default_workspace: Path) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._in_tool_call = False
        self.default_workspace = Path(default_workspace).resolve()
        self.default_workspace.mkdir(parents=True, exist_ok=True)

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def list_tools(self) -> list[dict[str, Any]]:
        return [tool.to_public_dict() for tool in self._tools.values()]

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def to_ollama_schemas(self, allowed_tools: list[str]) -> list[dict[str, Any]]:
        allowed_set = set(allowed_tools)
        return [
            tool.to_ollama_schema()
            for name, tool in self._tools.items()
            if name in allowed_set
        ]

    async def execute(
        self,
        name: str,
        raw_arguments: dict[str, Any] | str | None,
        *,
        allowed_tools: set[str],
        approved_tools: set[str],
        calls_used: int,
        max_calls: int,
        approval_mode: ApprovalMode = "suggest",
        ctx: ToolRuntimeContext | None = None,
        request_approval: Callable[[ToolDefinition, dict[str, Any], ToolPreview], Awaitable[tuple[bool, str] | bool]] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> ToolEvent:
        call_id = f"tool_{uuid.uuid4().hex[:8]}"
        tool = self._tools.get(name)
        label = tool.label if tool else name
        runtime_ctx = ctx or ToolRuntimeContext(workspace=WorkspaceSandbox(self.default_workspace))

        args_dict: dict[str, Any] = {}
        if isinstance(raw_arguments, str):
            try:
                parsed = json.loads(raw_arguments) if raw_arguments.strip() else {}
                args_dict = parsed if isinstance(parsed, dict) else {"value": parsed}
            except json.JSONDecodeError:
                return ToolEvent(
                    call_id=call_id,
                    name=name,
                    label=label,
                    status="validation_error",
                    reason="工具参数不是合法的 JSON",
                    risk_level=tool.risk_level if tool else "read_only",
                )
        elif isinstance(raw_arguments, dict):
            args_dict = raw_arguments

        if self._in_tool_call:
            return ToolEvent(
                call_id=call_id,
                name=name,
                label=label,
                arguments=args_dict,
                status="denied",
                reason="检测到工具递归调用，已拦截",
                risk_level=tool.risk_level if tool else "read_only",
            )

        if not tool:
            return ToolEvent(
                call_id=call_id,
                name=name,
                label=label,
                arguments=args_dict,
                status="denied",
                reason=f"未知工具：{name}",
            )

        if calls_used >= max_calls:
            return ToolEvent(
                call_id=call_id,
                name=name,
                label=label,
                arguments=args_dict,
                status="denied",
                risk_level=tool.risk_level,
                reason=f"已达到单轮工具调用次数上限（{max_calls} 次）",
            )

        if name not in allowed_tools:
            return ToolEvent(
                call_id=call_id,
                name=name,
                label=label,
                arguments=args_dict,
                status="denied",
                risk_level=tool.risk_level,
                reason="该工具未在本次会话的允许白名单中",
            )

        try:
            validated = tool.args_model.model_validate(args_dict)
        except ValidationError as exc:
            return ToolEvent(
                call_id=call_id,
                name=name,
                label=label,
                arguments=args_dict,
                status="validation_error",
                risk_level=tool.risk_level,
                reason=f"参数校验未通过：{exc.errors()[0].get('msg', '格式错误')}",
            )

        # Compute pre-execution preview / unified diff (validates workspace boundary BEFORE asking user!).
        preview = ToolPreview(summary=f"执行工具：{label}")
        if tool.preview_fn is not None:
            try:
                preview = tool.preview_fn(validated, runtime_ctx)
            except Exception as exc:
                return ToolEvent(
                    call_id=call_id,
                    name=name,
                    label=label,
                    arguments=validated.model_dump(),
                    status="error",
                    risk_level=tool.risk_level,
                    reason=str(exc),
                )

        # Enforce Codex approval gate (either pre-approved or live interactive approval callback).
        must_ask = tool.needs_approval_for_mode(approval_mode) and name not in approved_tools
        if must_ask:
            if request_approval is None:
                return ToolEvent(
                    call_id=call_id,
                    name=name,
                    label=label,
                    arguments=validated.model_dump(),
                    status="needs_approval",
                    risk_level=tool.risk_level,
                    reason="涉及修改或删除工作区文件，需用户确认后方可执行",
                    diff_preview=preview.diff_preview,
                    rel_path=preview.rel_path,
                )
            decision_result = await request_approval(tool, validated.model_dump(), preview)
            if isinstance(decision_result, tuple):
                approved, user_note = decision_result
            else:
                approved, user_note = bool(decision_result), ""
            if not approved:
                reason = "用户拒绝了此次文件改动请求"
                if user_note.strip():
                    reason += f"（用户补充意见：{user_note.strip()}）"
                return ToolEvent(
                    call_id=call_id,
                    name=name,
                    label=label,
                    arguments=validated.model_dump(),
                    status="denied",
                    risk_level=tool.risk_level,
                    reason=reason,
                    diff_preview=preview.diff_preview,
                    rel_path=preview.rel_path,
                )

        if cancel_event and cancel_event.is_set():
            return ToolEvent(
                call_id=call_id,
                name=name,
                label=label,
                arguments=validated.model_dump(),
                status="denied",
                risk_level=tool.risk_level,
                reason="请求已取消，跳过工具执行",
            )

        started = time.perf_counter()
        self._in_tool_call = True
        try:
            outcome = await asyncio.wait_for(tool.handler(validated, runtime_ctx), timeout=tool.timeout_s)
            output_text = outcome.output
            if len(output_text) > MAX_TOOL_OUTPUT_CHARS:
                output_text = output_text[:MAX_TOOL_OUTPUT_CHARS] + "\n…（工具输出过长，已按预算截断）"
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return ToolEvent(
                call_id=call_id,
                name=name,
                label=label,
                arguments=validated.model_dump(),
                status="completed",
                output=output_text,
                duration_ms=elapsed_ms,
                risk_level=tool.risk_level,
                diff_preview=outcome.diff_preview or preview.diff_preview,
                change_id=outcome.change_id,
                rel_path=outcome.rel_path or preview.rel_path,
                plan_steps=outcome.plan_steps,
            )
        except TimeoutError:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return ToolEvent(
                call_id=call_id,
                name=name,
                label=label,
                arguments=validated.model_dump(),
                status="timeout",
                duration_ms=elapsed_ms,
                risk_level=tool.risk_level,
                reason=f"工具执行超时（>{tool.timeout_s}s）",
            )
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return ToolEvent(
                call_id=call_id,
                name=name,
                label=label,
                arguments=validated.model_dump(),
                status="error",
                duration_ms=elapsed_ms,
                risk_level=tool.risk_level,
                reason=f"工具执行异常：{exc}",
            )
        finally:
            self._in_tool_call = False


def create_default_registry(workspace_dir: Path, drafts_dir: Path | None = None) -> ToolRegistry:
    registry = ToolRegistry(default_workspace=workspace_dir)
    draft_root = (drafts_dir or (workspace_dir / "drafts")).resolve()

    async def _tool_save_draft(args: SaveDraftArgs, ctx: ToolRuntimeContext) -> ToolOutcome:
        draft_root.mkdir(parents=True, exist_ok=True)
        target = (draft_root / f"{args.filename}.md").resolve()
        if draft_root not in target.parents:
            raise ValueError("目标路径越界，已拒绝写入")
        existed = target.is_file()
        before = target.read_text(encoding="utf-8", errors="replace") if existed else None
        diff = make_unified_diff(f"drafts/{target.name}", before, args.content)
        target.write_text(args.content, encoding="utf-8")
        change_id = None
        if ctx.record_change:
            change_id = ctx.record_change(
                session_id=ctx.session_id,
                run_id=ctx.run_id,
                workspace_dir=str(draft_root),
                rel_path=target.name,
                action="edit" if existed else "create",
                existed_before=existed,
                before_content=before,
                after_content=args.content,
                diff_preview=diff,
            )
        return ToolOutcome(
            output=json.dumps(
                {"saved_file": target.name, "bytes": len(args.content.encode("utf-8")), "change_id": change_id},
                ensure_ascii=False,
            ),
            diff_preview=diff,
            change_id=change_id,
            rel_path=target.name,
        )

    def _preview_save_draft(args: SaveDraftArgs, _: ToolRuntimeContext) -> ToolPreview:
        target = (draft_root / f"{args.filename}.md").resolve()
        before = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else None
        return ToolPreview(
            summary=f"保存草稿：{args.filename}.md",
            diff_preview=make_unified_diff(f"drafts/{args.filename}.md", before, args.content),
            rel_path=f"{args.filename}.md",
        )

    # 1. Codex planning & workspace discovery tools (read-only, concise descriptions to save prompt tokens)
    registry.register(
        ToolDefinition(
            name="update_plan",
            label="更新执行计划",
            description="更新当前多步任务的步骤清单（pending/in_progress/completed）。",
            risk_level="read_only",
            timeout_s=5.0,
            args_model=UpdatePlanArgs,
            handler=_tool_update_plan,
        )
    )
    registry.register(
        ToolDefinition(
            name="list_files",
            label="查看工作区文件",
            description="列出安全工作区目录与文件。",
            risk_level="read_only",
            timeout_s=8.0,
            args_model=ListFilesArgs,
            handler=_tool_list_files,
        )
    )
    registry.register(
        ToolDefinition(
            name="read_file",
            label="读取工作区文档",
            description="按行号读取工作区文档，支持文本、Word(.docx)、Excel(.xlsx)、PPT(.pptx) 与 PDF（仅相对路径）。",
            risk_level="read_only",
            timeout_s=12.0,
            args_model=ReadFileArgs,
            handler=_tool_read_file,
        )
    )
    registry.register(
        ToolDefinition(
            name="search_files",
            label="搜索工作区内容",
            description="在工作区文本及 Word/Excel/PPT/PDF 文档中按关键词搜索匹配行。",
            risk_level="read_only",
            timeout_s=15.0,
            args_model=SearchFilesArgs,
            handler=_tool_search_files,
        )
    )

    # 2. Codex workspace mutation tools (Diff preview + Approval gate + 1-click Undo)
    registry.register(
        ToolDefinition(
            name="apply_patch",
            label="局部修改文档（需确认）",
            description="精确替换工作区已有文档中的原文片段（支持撤销）。",
            risk_level="write_workspace",
            timeout_s=10.0,
            args_model=ApplyPatchArgs,
            handler=_tool_apply_patch,
            preview_fn=_preview_apply_patch,
        )
    )
    registry.register(
        ToolDefinition(
            name="write_file",
            label="新建或覆写文档（需确认）",
            description="在工作区内新建或写入纯文本文档（支持撤销；若需生成 Word/Excel/PDF 请用 create_office_document）。",
            risk_level="write_workspace",
            timeout_s=10.0,
            args_model=WriteFileArgs,
            handler=_tool_write_file,
            preview_fn=_preview_write_file,
        )
    )
    registry.register(
        ToolDefinition(
            name="create_office_document",
            label="生成办公文档（需确认）",
            description="在工作区内生成可打开的 Word(.docx)、Excel(.xlsx)、PDF(.pdf)、CSV(.csv)、Markdown 或文本文件（支持中文排版、多工作表、审批与一键撤销）。",
            risk_level="write_workspace",
            timeout_s=20.0,
            args_model=CreateOfficeDocArgs,
            handler=_tool_create_office_document,
            preview_fn=_preview_create_office_document,
        )
    )
    registry.register(
        ToolDefinition(
            name="delete_file",
            label="删除工作区文档（强制确认）",
            description="删除工作区指定文件（强制确认并保留撤销备份）。",
            risk_level="destructive",
            timeout_s=8.0,
            args_model=DeleteFileArgs,
            handler=_tool_delete_file,
            preview_fn=_preview_delete_file,
        )
    )

    # 3. Safe utility tools
    registry.register(
        ToolDefinition(
            name="get_current_time",
            label="本机时间",
            description="获取当前本机日期、时间和星期。",
            risk_level="read_only",
            timeout_s=5.0,
            args_model=EmptyArgs,
            handler=_tool_get_current_time,
        )
    )
    registry.register(
        ToolDefinition(
            name="analyze_text_structure",
            label="文本结构检查",
            description="统计文本字数、行数并提取日期与待办线索。",
            risk_level="read_only",
            timeout_s=8.0,
            args_model=AnalyzeTextArgs,
            handler=_tool_analyze_text,
        )
    )
    registry.register(
        ToolDefinition(
            name="safe_calculate",
            label="精确计算器",
            description="精确计算四则运算、百分比或乘方。",
            risk_level="read_only",
            timeout_s=5.0,
            args_model=CalculateArgs,
            handler=_tool_safe_calculate,
        )
    )
    registry.register(
        ToolDefinition(
            name="analyze_table",
            label="表格数据分析（全量精确计算）",
            description="对完整 Excel(.xlsx) 或 CSV/TSV（支持工作区路径 path 或本轮已上传附件 attachment_id）进行精确本地计算（求和、均值、最值、分类汇总、占比、筛选、排序、去重、空值统计、变化率、多工作表），不受预览行数限制。",
            risk_level="read_only",
            timeout_s=25.0,
            args_model=AnalyzeTableArgs,
            handler=_tool_analyze_table,
        )
    )
    registry.register(
        ToolDefinition(
            name="search_conversation_history",
            label="回查本会话历史原文与附件",
            description="按需从当前会话的原始历史消息（含已被无损压缩的早期原话）及已持久化的附件文字中精确检索具体数字、预算、地点、原话或后续更正决定。仅限当前会话，绝不跨会话或编造内容。",
            risk_level="read_only",
            timeout_s=10.0,
            args_model=SearchHistoryArgs,
            handler=_tool_search_conversation_history,
        )
    )
    registry.register(
        ToolDefinition(
            name="save_draft_note",
            label="保存到草稿箱（需确认）",
            description="将文本保存为本机 drafts 目录下的 Markdown 草稿（支持撤销）。",
            risk_level="write_workspace",
            timeout_s=8.0,
            args_model=SaveDraftArgs,
            handler=_tool_save_draft,
            preview_fn=_preview_save_draft,
            default_enabled=False,
        )
    )
    return registry
