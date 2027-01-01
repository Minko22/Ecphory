"""Explicit cloud profiles. Secrets are never part of SQLite, UI preferences or prompt history."""
from __future__ import annotations

import asyncio
import ctypes
import ipaddress
import json
import os
import re
import socket
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr, field_validator

from christmas_eve.runtime import ModelInfo

MODEL_PATTERN = r"[a-zA-Z0-9_][a-zA-Z0-9_./:@+-]{0,149}"
PRESETS = {
    "deepseek": ("DeepSeek", "https://api.deepseek.com"),
    "openai": ("OpenAI", "https://api.openai.com/v1"),
    "gemini": ("Gemini", "https://generativelanguage.googleapis.com/v1beta/openai"),
    "claude": ("Claude", "https://api.anthropic.com/v1"),
}


class CloudError(Exception):
    """Only fixed, safe messages are suitable for the UI."""


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)
    provider: Literal["openai", "deepseek", "gemini", "claude", "custom"]
    model: str
    api_key: SecretStr
    base_url: str = ""
    name: str = ""

    @field_validator("api_key")
    @classmethod
    def valid_key(cls, key):
        if not re.fullmatch(r"[!-~]{1,4096}", key.get_secret_value()):
            raise ValueError("key")
        return key

    @field_validator("model")
    @classmethod
    def valid_model(cls, value):
        if not re.fullmatch(MODEL_PATTERN, value):
            raise ValueError("model")
        return value

    @field_validator("name")
    @classmethod
    def valid_name(cls, value):
        if len(value) > 40 or not value.isprintable():
            raise ValueError("name")
        return value

    @field_validator("base_url")
    @classmethod
    def valid_url(cls, value):
        if not value:
            return ""
        value = value.rstrip("/")
        if not re.fullmatch(r"https://[a-zA-Z0-9.-]+(?::[0-9]{1,5})?(?:/[\w.~-]+)*", value, re.ASCII):
            raise ValueError("url")
        url = urlsplit(value)
        if not url.hostname or "." not in url.hostname or url.port == 0 or ".." in value:
            raise ValueError("host")
        if url.path.endswith(("/chat/completions", "/messages")):
            raise ValueError("base URL only")
        return value

    @property
    def endpoint(self):
        if self.provider == "custom":
            if not self.base_url:
                raise CloudError("请填写自定义服务的 HTTPS 基础地址。")
            return self.base_url
        return PRESETS[self.provider][1]

    def info(self, uid):
        site = urlsplit(self.endpoint).netloc
        brand = PRESETS.get(self.provider, ("自定义", ""))[0]
        label = (self.name or brand) + " · " + self.model
        return ModelInfo(id=uid, label=label, provider="cloud", trust_zone="cloud",
                         execution_location=site, note="云端文字对话 · " + site + " · 记忆和工具默认关闭，可按对话授权")


def _protect(raw: bytes, *, decrypt=False) -> bytes:
    """Windows DPAPI, current user scope only, never fall back to plaintext."""
    if sys.platform != "win32":
        raise CloudError("此系统仅支持本次运行使用，请取消保存到本机。")

    class Blob(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.c_void_p)]

    buf = ctypes.create_string_buffer(raw)
    inp, out = Blob(len(raw), ctypes.addressof(buf)), Blob()
    lib = ctypes.windll.crypt32
    fn = lib.CryptUnprotectData if decrypt else lib.CryptProtectData
    if not fn(ctypes.byref(inp), None, None, None, None, 1, ctypes.byref(out)):
        raise CloudError("无法使用当前 Windows 账户加解密，请改为仅本次运行使用。")
    try:
        return ctypes.string_at(out.data, out.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(out.data))


class _ToolStream:
    """Buffer fragmented calls. Never dispatch a partial or unadvertised request."""

    def __init__(self, tools):
        self.names = {t["function"]["name"] for t in tools}
        self.parts = {}
        self.reasoning = ""
        self.finished = False

    def feed(self, index, *, uid=None, name=None, args=None, initial=None, signature=None):
        if not self.names or self.finished or type(index) is not int or not 0 <= index < 64:
            raise CloudError("收到未授权或格式错误的工具请求，已拦截。")
        part = self.parts.setdefault(index, {"id": "", "name": "", "json": ""})
        if uid:
            part["id"] += uid
        if name:
            part["name"] += name
        if args:
            part["json"] += args
        if initial:
            part["input"] = initial
        if signature:
            part["signature"] = signature
        if len(self.parts) > 12 or len(part["json"]) > 65536 or len(part["id"]) > 512 or len(part["name"]) > 128:
            raise CloudError("云端工具请求过大，已拦截。")

    def complete(self):
        calls = []
        ids = set()
        for _, part in sorted(self.parts.items()):
            uid, name = part["id"], part["name"]
            args = json.loads(part["json"]) if part["json"] else part.get("input", {})
            json.dumps(args, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if (not self.finished or name not in self.names or not uid or uid in ids
                    or not isinstance(args, dict)):
                raise CloudError("云端工具请求不完整或超出本次授权，未执行。")
            ids.add(uid)
            calls.append(dict(id=uid, name=name, arguments=args, signature=part.get("signature")))
        return {"calls": calls, "reasoning": self.reasoning}


def append_tool_results(provider, messages, text, batch, results):
    """Only send explicitly released results. Protocol metadata lives for this turn only."""
    calls = batch["calls"]
    if provider == "claude":
        blocks = [{"type": "text", "text": text}] if text else []
        blocks.extend(dict(type="tool_use", id=c["id"], name=c["name"], input=c["arguments"]) for c in calls)
        messages.append(dict(role="assistant", content=blocks))
        messages.append(dict(role="user", content=[
            dict(type="tool_result", tool_use_id=c["id"], content=result)
            for c, result in zip(calls, results, strict=True)]))
        return
    items = []
    for call in calls:
        item = dict(type="function", id=call["id"], function=dict(
            name=call["name"], arguments=json.dumps(call["arguments"], ensure_ascii=False)))
        if provider == "gemini" and call["signature"]:
            item["extra_content"] = {"google": {"thought_signature": call["signature"]}}
        items.append(item)
    message = dict(role="assistant", content=text or None, tool_calls=items)
    if provider == "deepseek" and batch["reasoning"]:
        message["reasoning_content"] = batch["reasoning"]
    messages.append(message)
    messages.extend(dict(role="tool", tool_call_id=c["id"], content=result)
                    for c, result in zip(calls, results, strict=True))


class CloudServices:
    def __init__(self, folder: Path, *, transport=None):
        self.folder = folder
        self.transport = transport
        self.profiles: dict[str, Profile] = {}
        self.saved: set[str] = set()
        self.unreadable = False
        if sys.platform == "win32" and folder.is_dir():
            for path in folder.glob("*.dpapi"):
                if not re.fullmatch("[a-f0-9]{32}", path.stem):
                    continue
                try:
                    p = Profile.model_validate_json(_protect(path.read_bytes(), decrypt=True))
                    uid = "cloud:" + path.stem
                    p.info(uid)
                    self.profiles[uid] = p
                    self.saved.add(uid)
                except (ValueError, OSError, CloudError):
                    self.unreadable = True

    def models(self):
        return [p.info(uid) for uid, p in self.profiles.items()]

    def describe(self):
        return dict(
            can_save=sys.platform == "win32", unreadable=self.unreadable,
            presets={k: dict(label=v[0], url=v[1]) for k, v in PRESETS.items()},
            profiles=[dict(id=k, provider=p.provider, model=p.model, name=p.name,
                           url=p.endpoint, saved=k in self.saved) for k, p in self.profiles.items()],
        )

    def get(self, uid):
        if uid not in self.profiles:
            raise CloudError("云端服务不可用，请检查模型服务设置。不会自动切换。")
        return self.profiles[uid]

    def add(self, p: Profile, save: bool):
        if p.api_key.get_secret_value() in (p.name, p.model) or p.api_key.get_secret_value() in p.endpoint:
            raise CloudError("请勿将密钥填写在名称或地址中。")
        uid = "cloud:" + uuid.uuid4().hex
        p.info(uid)
        if save:
            blob = _protect(json.dumps({**p.model_dump(), "api_key": p.api_key.get_secret_value()}).encode())
            self.folder.mkdir(parents=True, exist_ok=True)
            path = self.folder / (uid[6:] + ".dpapi")
            with tempfile.NamedTemporaryFile(dir=self.folder, delete=False) as f:
                temp = Path(f.name)
                f.write(blob)
            try:
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
            self.saved.add(uid)
        self.profiles[uid] = p
        return uid

    def remove(self, uid):
        self.get(uid)
        if uid in self.saved:
            (self.folder / (uid[6:] + ".dpapi")).unlink(missing_ok=True)
            self.saved.remove(uid)
        del self.profiles[uid]

    async def _check_address(self, p):
        if p.provider == "custom" and self.transport is None:
            target = urlsplit(url)
            hosts = await asyncio.get_running_loop().getaddrinfo(
                target.hostname, target.port or 443, type=socket.SOCK_STREAM)
            if not hosts or any(not ipaddress.ip_address(x[4][0]).is_global for x in hosts):
                raise CloudError("自定义云端服务必须使用公共 HTTPS 地址。")

    async def list_models(self, p):
        try:
            async with asyncio.timeout(20):
                await self._check_address(p)
                async with httpx.AsyncClient(transport=self.transport, trust_env=False, follow_redirects=False,
                                             timeout=15) as client:
                    async with client.stream("GET", p.endpoint + "/models", headers=self._headers(p)) as r:
                        if r.status_code in (401, 403):
                            raise CloudError("无法读取列表，请检查 API Key 和服务权限。")
                        if r.status_code != 200:
                            raise CloudError("此地址未提供模型列表，可手动输入模型名称。")
                        data = bytearray()
                        async for chunk in r.aiter_bytes():
                            data.extend(chunk)
                            if len(data) > 2_000_000:
                                raise CloudError("服务返回的列表过大，请手动输入模型名。")
            obj = json.loads(data)
            ids = set()
            for item in obj.get("data", []):
                name = item.get("id", "")
                if (isinstance(name, str) and p.api_key.get_secret_value() not in name
                        and re.fullmatch(MODEL_PATTERN, name)):
                    ids.add(name)
            if not ids:
                raise CloudError("没有找到可选模型，请手动填写。")
            return sorted(ids)
        except (ValueError, TypeError, AttributeError, OSError, TimeoutError, httpx.HTTPError):
            raise CloudError("读取列表失败，请核对服务地址或手动输入模型名。") from None

    @staticmethod
    def _headers(p):
        key = p.api_key.get_secret_value()
        if p.provider == "claude":
            return {"x-api-key": key, "anthropic-version": "2023-06-01"}
        return {"Authorization": "Bearer " + key}

    async def stream(self, p: Profile, messages: list[dict], limit: int, tools=()):
        claude = p.provider == "claude"
        url = p.endpoint + ("/messages" if claude else "/chat/completions")
        headers = self._headers(p)
        payload = {"model": p.model, "messages": messages, "stream": True,
                   "max_completion_tokens" if p.provider == "openai" else "max_tokens": limit}
        pending = _ToolStream(tools)
        if tools:
            payload["tools"] = [
                dict(name=f["name"], description=f["description"], input_schema=f["parameters"])
                for f in (tool["function"] for tool in tools)
            ] if claude else tools
        try:
            await self._check_address(p)
            async with httpx.AsyncClient(transport=self.transport, trust_env=False, follow_redirects=False,
                                         timeout=httpx.Timeout(90, connect=10)) as client:
                async with client.stream("POST", url, json=payload, headers=headers) as r:
                    if r.status_code != 200:
                        why = {401: "请检查 API Key", 403: "请检查访问权限和密钥",
                               404: "请检查基础地址或模型名", 429: "额度不足或请求频繁",
                               402: "账户余额不足", 400: "模型名或参数不受支持"}.get(
                                   r.status_code, "请检查服务地址或稍后再试")
                        if tools and r.status_code in (400, 422):
                            why = "请确认模型支持工具调用，或关闭工具后重试"
                        raise CloudError(f"云端请求失败（{r.status_code}），{why}。")
                    seen = False
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw:
                            continue
                        obj = {} if raw == "[DONE]" else json.loads(raw)
                        if (not claude and raw == "[DONE]") or (claude and obj.get("type") == "message_stop"):
                            if pending.parts:
                                yield pending.complete()
                            elif not seen:
                                raise CloudError("云端没有返回正文，请检查模型或增加输出预算。")
                            return
                        if obj.get("error") or obj.get("type") == "error":
                            raise CloudError("服务返回错误，请检查模型权限与额度。")
                        if claude:
                            block = obj.get("content_block", {})
                            delta = obj.get("delta", {})
                            if obj.get("type") == "content_block_start" and block.get("type") == "tool_use":
                                pending.feed(obj["index"], uid=block["id"], name=block["name"], initial=block.get("input"))
                            if delta.get("type") == "input_json_delta":
                                pending.feed(obj["index"], args=delta["partial_json"])
                            piece = delta.get("text") if delta.get("type") == "text_delta" else None
                            reason = delta.get("stop_reason")
                            usage = obj.get("usage") or obj.get("message", {}).get("usage")
                        else:
                            choice = (obj.get("choices") or [{}])[0]
                            delta = choice.get("delta") or {}
                            piece = delta.get("content")
                            if tools and p.provider == "deepseek":
                                pending.reasoning += delta.get("reasoning_content") or ""
                            for call in delta.get("tool_calls") or []:
                                fn = call.get("function") or {}
                                sig = (call.get("extra_content") or {}).get("google", {}).get("thought_signature")
                                pending.feed(call["index"], uid=call.get("id"), name=fn.get("name"),
                                             args=fn.get("arguments"), signature=sig)
                            reason = choice.get("finish_reason")
                            usage = obj.get("usage")
                        if reason:
                            pending.finished = reason == ("tool_use" if claude else "tool_calls")
                        if isinstance(piece, str) and piece:
                            seen = True
                            yield {"text": piece}
                        if reason in ("max_tokens", "length"):
                            yield {"truncated": True}
                        if isinstance(usage, dict):
                            for name, field in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
                                count = usage.get(name, usage.get(field))
                                if isinstance(count, int):
                                    yield {name: count}
                    raise CloudError("云端连接提前结束或不支持流式聊天，请检查服务设置。")
        except (httpx.TimeoutException, TimeoutError):
            raise CloudError("云端连接超时，请稍后重试。") from None
        except (ValueError, TypeError, AttributeError, KeyError, IndexError, RecursionError, OSError, httpx.HTTPError):
            raise CloudError("无法连接云端或响应格式不兼容，请检查地址、网络与模型。") from None

    async def test(self, p):
        async with asyncio.timeout(30):
            async for _ in self.stream(p, [{"role": "user", "content": "Reply only OK."}], 256):
                pass
