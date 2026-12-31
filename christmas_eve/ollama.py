from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx

from christmas_eve.runtime import ModelInfo

MOCK_MODEL_ID = "mock/offline-harness"


def _ns_to_ms(value: int | None) -> int | None:
    if value is None:
        return None
    return int(value / 1_000_000)


class Ollama:
    trust_zone = "local"
    execution_location = "本机 Ollama (127.0.0.1)"

    def __init__(self, client: httpx.AsyncClient):
        self.client = client
        self._capabilities_cache: dict[str, list[str]] = {}

    async def _inspect_capabilities(self, model_name: str, cache_key: str) -> list[str]:
        if cache_key in self._capabilities_cache:
            return self._capabilities_cache[cache_key]
        try:
            res = await self.client.post("/api/show", json={"model": model_name}, timeout=5)
            if res.is_success:
                data = res.json()
                caps = data.get("capabilities")
                if isinstance(caps, list) and caps:
                    self._capabilities_cache[cache_key] = [str(c) for c in caps]
                    return self._capabilities_cache[cache_key]
        except (httpx.HTTPError, ValueError, TypeError):
            pass
        return ["completion"]

    async def model_infos(self) -> list[ModelInfo]:
        response = await self.client.get("/api/tags", timeout=5)
        response.raise_for_status()
        raw_models = response.json().get("models", [])
        infos: list[ModelInfo] = []
        weight_groups: dict[tuple, list[str]] = {}
        info_sigs: list[tuple] = []
        for item in raw_models:
            name = item.get("name", "")
            if not name:
                continue
            if item.get("remote_host") or name.endswith(":cloud"):
                continue
            tag_caps = item.get("capabilities")
            if isinstance(tag_caps, list):
                caps = [str(c) for c in tag_caps]
            else:
                digest = str(item.get("digest") or name)
                caps = await self._inspect_capabilities(name, f"{name}:{digest}")
            if "completion" not in caps:
                continue
            details = item.get("details") or {}
            sig = (
                details.get("family"),
                details.get("parameter_size"),
                details.get("quantization_level"),
                item.get("size"),
            )
            if sig[3]:
                weight_groups.setdefault(sig, []).append(name)
            info_sigs.append(sig)
            infos.append(
                ModelInfo(
                    id=name,
                    label=name,
                    provider="ollama",
                    trust_zone="local",
                    execution_location=self.execution_location,
                    capabilities=caps,
                    size_bytes=item.get("size"),
                )
            )
        for info, sig in zip(infos, info_sigs):
            peers = [p for p in weight_groups.get(sig, []) if p != info.id]
            if peers:
                info.note = f"与 {peers[0]} 底层权重相同，固定选其中一个可避免反复重载显存（省约 10 秒）"
        return infos

    async def models(self) -> list[str]:
        return [m.id for m in await self.model_infos()]

    async def stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        think: bool | None = None,
        tools: list[dict[str, Any]] | None = None,
        capabilities: list[str] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        options: dict[str, Any] = {}
        if num_ctx is not None:
            options["num_ctx"] = int(num_ctx)
        if num_predict is not None:
            options["num_predict"] = int(num_predict)
        if options:
            payload["options"] = options
        if think is not None and (capabilities is None or "thinking" in capabilities):
            payload["think"] = bool(think)
        if tools and (capabilities is None or "tools" in capabilities):
            payload["tools"] = tools

        async with self.client.stream("POST", "/api/chat", json=payload) as response:
            response.raise_for_status()
            line_iter = response.aiter_lines()
            while True:
                if cancel_event and cancel_event.is_set():
                    raise asyncio.CancelledError("Run cancelled by user")

                if cancel_event is not None:
                    next_task = asyncio.create_task(line_iter.__anext__())
                    cancel_task = asyncio.create_task(cancel_event.wait())
                    try:
                        done, pending = await asyncio.wait(
                            {next_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED,
                        )
                    except asyncio.CancelledError:
                        # Preemption may arrive before either side of the stream read finishes.
                        next_task.cancel()
                        cancel_task.cancel()
                        await asyncio.gather(next_task, cancel_task, return_exceptions=True)
                        raise
                    for task in pending:
                        task.cancel()
                    if cancel_task in done and cancel_event.is_set():
                        raise asyncio.CancelledError("Run cancelled by user")
                    try:
                        line = next_task.result()
                    except StopAsyncIteration:
                        break
                else:
                    try:
                        line = await line_iter.__anext__()
                    except StopAsyncIteration:
                        break

                if not line.strip():
                    continue
                frame = json.loads(line)
                if frame.get("error"):
                    raise ValueError(f"Ollama error: {frame.get('error')}")
                msg = frame.get("message") or {}
                if thinking := msg.get("thinking"):
                    if think is not None:
                        yield {"thinking": thinking}
                if text := msg.get("content"):
                    yield {"text": text}
                if tool_calls := msg.get("tool_calls"):
                    yield {"tool_calls": tool_calls}
                if frame.get("done"):
                    done_event: dict[str, Any] = {
                        "done": True,
                        "input_tokens": frame.get("prompt_eval_count"),
                        "output_tokens": frame.get("eval_count"),
                    }
                    if frame.get("load_duration") is not None:
                        done_event["load_ms"] = _ns_to_ms(frame.get("load_duration"))
                    if frame.get("prompt_eval_duration") is not None:
                        done_event["prompt_eval_ms"] = _ns_to_ms(frame.get("prompt_eval_duration"))
                    if frame.get("eval_duration") is not None:
                        done_event["eval_ms"] = _ns_to_ms(frame.get("eval_duration"))
                    if frame.get("total_duration") is not None:
                        done_event["total_duration_ms"] = _ns_to_ms(frame.get("total_duration"))
                    yield done_event
                    return
        raise ValueError("Incomplete stream")


class MockModel:
    """
    Zero-GPU offline model simulator supporting:
    - Full multi-step Codex workflows (plan -> list -> read -> patch/write with approval -> final summary)
    - Safe utility tool calls (time / calculator / draft)
    - Memory adherence, one-time instructions, and immediate cancellation
    """

    trust_zone = "mock"
    execution_location = "本机离线模拟模式（无需 GPU）"

    def __init__(self, chunk_delay_s: float = 0.012):
        self.chunk_delay_s = chunk_delay_s

    async def model_infos(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                id=MOCK_MODEL_ID,
                label="离线模拟助手（测试用）",
                provider="mock",
                trust_zone="mock",
                execution_location=self.execution_location,
                capabilities=["completion", "thinking", "tools", "vision"],
            )
        ]

    async def models(self) -> list[str]:
        return [MOCK_MODEL_ID]

    async def stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        think: bool | None = None,
        tools: list[dict[str, Any]] | None = None,
        capabilities: list[str] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        last_msg = messages[-1]
        all_text = "\n".join(str(m.get("content", "")) for m in messages)
        tool_names = {t["function"]["name"] for t in (tools or [])}

        latest_user_text = ""
        latest_user_images: list[str] = []
        for msg in reversed(messages):
            if msg.get("role") == "user":
                latest_user_text = str(msg.get("content", ""))
                imgs = msg.get("images")
                if isinstance(imgs, list):
                    latest_user_images = [str(x) for x in imgs if x]
                break

        req_match = re.search(r"<user_request>\s*(.*?)\s*</user_request>", latest_user_text, re.S)
        req_text = req_match.group(1).strip() if req_match else latest_user_text.strip()
        docs_match = re.search(r"<attached_documents[^>]*>(.*?)</attached_documents>", latest_user_text, re.S)
        docs_block = docs_match.group(1).strip() if docs_match else ""
        nb_match = re.search(r'<notebook_sources[^>]*notebook="([^"]*)"[^>]*>(.*?)</notebook_sources>', latest_user_text, re.S)
        nb_title = nb_match.group(1).strip() if nb_match else ""
        nb_block = nb_match.group(2).strip() if nb_match else ""
        imgs_match = re.search(r"<attached_images[^>]*>(.*?)</attached_images>", latest_user_text, re.S)
        imgs_block = imgs_match.group(1).strip() if imgs_match else ""

        # --- Codex Multi-Step Workspace Simulation ---
        tool_msgs = [str(m.get("content", "")) for m in messages if m.get("role") == "tool"]
        is_codex_demo = any(k in req_text for k in ("整理工作区", "修改示例", "整理示例", "工作区文档"))

        if is_codex_demo and {"update_plan", "list_files", "read_file", "write_file"}.issubset(tool_names):
            if not tool_msgs:
                yield {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "update_plan",
                                "arguments": {
                                    "steps": [
                                        {"step": "查看安全工作区中的现有文档", "status": "in_progress"},
                                        {"step": "读取原始会议记录并提取待办项", "status": "pending"},
                                        {"step": "生成整理后的待办清单文档（等待你确认）", "status": "pending"},
                                    ]
                                },
                            }
                        },
                        {"function": {"name": "list_files", "arguments": {"path": ".", "max_depth": 2}}},
                    ]
                }
                yield {"done": True, "input_tokens": 55, "output_tokens": 35}
                return

            has_read = any('name="read_file"' in t for t in tool_msgs)
            has_write = any('name="write_file"' in t for t in tool_msgs)

            if not has_read:
                yield {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "update_plan",
                                "arguments": {
                                    "steps": [
                                        {"step": "查看安全工作区中的现有文档", "status": "completed"},
                                        {"step": "读取原始会议记录并提取待办项", "status": "in_progress"},
                                        {"step": "生成整理后的待办清单文档（等待你确认）", "status": "pending"},
                                    ]
                                },
                            }
                        },
                        {
                            "function": {
                                "name": "read_file",
                                "arguments": {"path": "示例-本周会议记录.md", "start_line": 1, "end_line": 100},
                            }
                        },
                    ]
                }
                yield {"done": True, "input_tokens": 90, "output_tokens": 38}
                return

            if not has_write:
                organized = (
                    "# 本周会议待办清单（已按规则整理）\n\n"
                    "| 待办人 | 任务内容 | 截止日期 |\n"
                    "|---|---|---|\n"
                    "| 张明 | 完成活动海报初稿 | 下周三前 |\n"
                    "| 李华 | 联系活动场地 | 待确认 |\n"
                    "| 王芳 | 整理活动预算表发群里 | 明天 |\n\n"
                    "## 共识结论\n"
                    "- 先开展小范围 10 人试访，收集真实使用困难。\n"
                )
                yield {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "update_plan",
                                "arguments": {
                                    "steps": [
                                        {"step": "查看安全工作区中的现有文档", "status": "completed"},
                                        {"step": "读取原始会议记录并提取待办项", "status": "completed"},
                                        {"step": "生成整理后的待办清单文档（等待你确认）", "status": "in_progress"},
                                    ]
                                },
                            }
                        },
                        {
                            "function": {
                                "name": "write_file",
                                "arguments": {"path": "整理结果-会议待办.md", "content": organized},
                            }
                        },
                    ]
                }
                yield {"done": True, "input_tokens": 130, "output_tokens": 60}
                return

            # Finalize plan after write_file succeeded or was rejected.
            write_denied = any('name="write_file" status="denied"' in t for t in tool_msgs)
            has_final_plan = False
            latest = tool_msgs[-1]
            if latest.startswith('<tool_result name="update_plan" status="completed">'):
                steps = json.loads(latest.split("\n", 1)[1].rsplit("\n", 1)[0])["steps"]
                has_final_plan = bool(steps) and all(s["status"] == "completed" for s in steps)
            if not has_final_plan and not write_denied:
                yield {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "update_plan",
                                "arguments": {
                                    "steps": [
                                        {"step": "查看安全工作区中的现有文档", "status": "completed"},
                                        {"step": "读取原始会议记录并提取待办项", "status": "completed"},
                                        {"step": "生成整理后的待办清单文档（等待你确认）", "status": "completed"},
                                    ]
                                },
                            }
                        }
                    ]
                }
                yield {"done": True, "input_tokens": 150, "output_tokens": 30}
                return

        # --- Single-Step Safe Utility Tool Simulation ---
        if last_msg.get("role") == "user":
            if any(k in req_text for k in ("现在几点", "今天几号", "当前时间")) and "get_current_time" in tool_names:
                yield {"tool_calls": [{"function": {"name": "get_current_time", "arguments": {}}}]}
                yield {"done": True, "input_tokens": 40, "output_tokens": 12}
                return
            calc_match = re.search(r"计算[:：\s]*([0-9+\-*/().%\s]+)", req_text)
            if calc_match and "safe_calculate" in tool_names:
                yield {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "safe_calculate",
                                "arguments": {"expression": calc_match.group(1).strip()},
                            }
                        }
                    ]
                }
                yield {"done": True, "input_tokens": 42, "output_tokens": 14}
                return
            if "保存草稿" in req_text and "save_draft_note" in tool_names:
                yield {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "save_draft_note",
                                "arguments": {"filename": "test_draft", "content": req_text},
                            }
                        }
                    ]
                }
                yield {"done": True, "input_tokens": 45, "output_tokens": 18}
                return

        if think:
            for chunk in ("正在检查上下文、工作区规则与已注入习惯…", "准备生成清晰结果。"):
                if cancel_event and cancel_event.is_set():
                    raise asyncio.CancelledError("Cancelled")
                yield {"thinking": chunk}
                await asyncio.sleep(self.chunk_delay_s)

        mem_match = re.search(r"<user_memory_context[^>]*>(.*?)</user_memory_context>", latest_user_text, re.S)
        mem_block = mem_match.group(1).strip() if mem_match else ""
        once_match = re.search(r"<one_time_instruction[^>]*>(.*?)</one_time_instruction>", latest_user_text, re.S)
        once_block = once_match.group(1).strip() if once_match else ""

        if "英文" in once_block or "english" in once_block.lower():
            reply = f"[Mock English Reply] Received your request: {req_text}"
        elif is_codex_demo and tool_msgs:
            if any('name="write_file" status="denied"' in t for t in tool_msgs):
                reply = "好的，你拒绝了写入「整理结果-会议待办.md」，我已停止改动文件。如果你希望只修改原文件或换个格式，直接告诉我即可。"
            else:
                reply = (
                    "已经按计划完成全部步骤：\n"
                    "1. 检查了工作区并读取了 `示例-本周会议记录.md`；\n"
                    "2. 经你确认后，生成了新文档 `整理结果-会议待办.md`（李华的未知截止日期已标为「待确认」）。\n"
                    "如果觉得不满意，点击上方卡片里的「↩️ 撤销此改动」即可立刻恢复。"
                )
        elif "待办人" in mem_block and "截止日期" in mem_block:
            reply = (
                "【已按你的习惯整理会议记录】\n"
                "- 待办人：见原文提及人员\n"
                "- 截止日期：原文未明确的项已标为「待确认」\n"
                f"- 原文摘要：{req_text[:120]}"
            )
        elif tool_msgs:
            reply = f"【模拟模式 · 已结合工具结果】\n工具返回：{tool_msgs[-1]}\n针对你的问题「{req_text[:60]}」已处理完成。"
        elif nb_block:
            snippet = re.sub(r"\s+", " ", nb_block)[:260]
            reply = (
                f"【笔记本「{nb_title}」· 离线模拟基于资料回答】\n"
                f"- 已参考笔记本来源（含 [来源1]）：{snippet}\n"
                f"- 针对你的问题「{req_text[:100]}」：以上结论均取自当前已勾选的资料来源；未提及的细节标为「资料中未提及」。"
            )
        elif docs_block or latest_user_images:
            parts: list[str] = ["【离线模拟 · 已读取附带的多模态材料】"]
            if docs_block:
                snippet = re.sub(r"\s+", " ", docs_block)[:220]
                parts.append(f"- 文档解析片段：{snippet}")
            if latest_user_images:
                img_note = imgs_block.replace("\n", "；") if imgs_block else f"共 {len(latest_user_images)} 张图片"
                parts.append(f"- 收到视觉图片（{len(latest_user_images)} 张）：{img_note}")
            parts.append(f"- 你的问题：{req_text[:120]}")
            reply = "\n".join(parts)
        elif any(k in req_text for k in ("什么模型", "你是谁", "运行在哪")):
            reply = f"我当前是离线模拟模型「{MOCK_MODEL_ID}」，运行在「{self.execution_location}」，用于零显存验证全部护栏与审批流程。"
        else:
            canary = re.search(r"(CANARY_[A-Za-z0-9]+)", mem_block)
            suffix = f"\n{canary.group(1)}" if canary else ""
            reply = f"【离线模拟回复】已收到：{req_text[:160]}{suffix}"

        step = 14
        for idx in range(0, len(reply), step):
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("Cancelled")
            yield {"text": reply[idx : idx + step]}
            await asyncio.sleep(self.chunk_delay_s)

        yield {
            "done": True,
            "input_tokens": max(10, len(all_text) // 2),
            "output_tokens": max(8, len(reply) // 2),
            "load_ms": 0,
            "prompt_eval_ms": 5,
            "eval_ms": int(max(1, len(reply) / step) * self.chunk_delay_s * 1000),
        }
