from __future__ import annotations

import ast
import asyncio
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
    for item in ctx.workspace.list_tree(args.path, max_depth=4, max_entries=200):
        if item["type"] != "file" or item.get("size_bytes", 0) > MAX_TEXT_FILE_BYTES:
            continue
        fp = ctx.workspace.root / item["path"]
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
    before = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else None
    action_cn = "覆盖写入已有文件" if before is not None else "新建文件"
    diff = make_unified_diff(rel, before, args.content)
    return ToolPreview(summary=f"{action_cn}：{rel}", diff_preview=diff, rel_path=rel)


async def _tool_write_file(args: WriteFileArgs, ctx: ToolRuntimeContext) -> ToolOutcome:
    target, rel = ctx.workspace.resolve_path(args.path)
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
            description="按行号读取工作区文本文件（仅相对路径）。",
            risk_level="read_only",
            timeout_s=8.0,
            args_model=ReadFileArgs,
            handler=_tool_read_file,
        )
    )
    registry.register(
        ToolDefinition(
            name="search_files",
            label="搜索工作区内容",
            description="在工作区文本文件中按关键词搜索匹配行。",
            risk_level="read_only",
            timeout_s=10.0,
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
            description="在工作区内新建或写入文档（支持撤销）。",
            risk_level="write_workspace",
            timeout_s=10.0,
            args_model=WriteFileArgs,
            handler=_tool_write_file,
            preview_fn=_preview_write_file,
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
