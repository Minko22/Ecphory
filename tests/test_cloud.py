import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

from apps.assistant.api import app
from christmas_eve.backup import create_personal_backup_zip
from christmas_eve.cloud import CloudServices, Profile
from christmas_eve.harness import HarnessRequest


def reply(*events):
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, text="".join(
        "data: " + (e if isinstance(e, str) else json.dumps(e)) + "\n\n" for e in events))


class CloudTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        (self.workspace / "AGENTS.md").write_text("PRIVATE_RULE", encoding="utf8")
        env = patch.dict(os.environ, CE_DATA_DIR=temp.name, CE_WORKSPACE_DIR=str(self.workspace),
                         CE_SAFE_MODE="0", CE_DISABLE_TOKEN_AUTH="0", CE_SYSTEM_PROMPT="PRIVATE_SYSTEM")
        env.start()
        self.addCleanup(env.stop)
        self.client = self.enterContext(TestClient(app))
        self.headers = {"X-CE-Token": self.client.get("/").headers["X-CE-Token"]}
        self.h = app.state.harness
        self.h.ollama.model_infos = AsyncMock(return_value=[])
        self.calls = []
        self.h.cloud.transport = httpx.MockTransport(self.provider)
        self.profile = {"provider": "deepseek", "api_key": "fake-test-key-only", "model": "demo-model"}

    def provider(self, req):
        self.calls.append(req)
        if req.url.host == "api.anthropic.com":
            return reply({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "已收到"}},
                         {"type": "message_stop"})
        return reply({"choices": [{"delta": {"content": "已"}}]},
                     {"choices": [{"delta": {"content": "收到"}}]}, "[DONE]")

    def add(self, provider="deepseek", **extra):
        result = self.client.post("/api/cloud", headers=self.headers,
                                  json={**self.profile, "provider": provider, **extra})
        self.assertEqual(result.status_code, 200, result.text)
        return result.json()["id"]

    def chat(self, uid, **extra):
        resp = self.client.post("/api/harness/chat", headers=self.headers, json={
            "model": uid, "cloud_consent": uid, "message": "测试", **extra,
        })
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertNotIn(self.profile["api_key"], resp.text)
        return [json.loads(line) for line in resp.text.splitlines()]

    def interact(self, uid, approve=True, **kwargs):
        async def run():
            events = []
            req = HarnessRequest(model=uid, cloud_consent=uid,
                                 **{"message": "我的回复偏好是什么？", **kwargs})
            async for event in self.h.run_stream(req):
                events.append(event)
                if event["type"] == "approval_required":
                    self.assertTrue(self.h.decide_approval(event["approval_id"], approve=approve))
            self.assertFalse(self.h._pending_approvals)
            return events
        return asyncio.run(run())

    def scripted(self, *responses):
        queue = iter(responses)

        def send(req):
            self.calls.append(req)
            return next(queue)
        self.h.cloud.transport = httpx.MockTransport(send)

    @staticmethod
    def tool(name, args, finish="tool_calls"):
        arg = json.dumps(args)
        return reply(
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "op1",
                "function": {"name": name, "arguments": arg[:3]}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": arg[3:]}}]},
                          "finish_reason": finish}]}, "[DONE]")

    def test_memory_preview_rejection_scope_and_followup(self):
        uid = self.add()
        mem = self.h.storage.create_memory("请用中文简短回复 UNIQUE", source_note="PRIVATE_NOTE")
        hidden = self.h.storage.create_memory("请用中文简短回复 PRIVATE_DISABLED")
        self.h.storage.update_memory(hidden.id, enabled=False)
        declined = self.interact(uid, cloud_memory=True, approve=False)
        self.assertEqual(declined[-1]["type"], "error", declined)
        self.assertFalse(self.calls)
        events = self.interact(uid, cloud_memory=True)
        display = next(e["share_text"] for e in events if e["type"] == "approval_required")
        self.assertIn(mem.content, display)
        payload = json.loads(self.calls[-1].content)
        self.assertNotIn("tools", payload)
        self.assertIn(display, payload["messages"][0]["content"])
        self.assertNotIn(mem.id.encode(), self.calls[-1].content)
        self.assertNotIn(b"PRIVATE", self.calls[-1].content)
        sid = events[-1]["session_id"]
        self.assertEqual(self.h.storage.get_memory(mem.id).use_count, 1)
        self.assertNotIn("UNIQUE", str(self.h.storage.list_messages(sid)))
        self.chat(uid, session_id=sid, message="继续")
        self.assertEqual(json.loads(self.calls[-1].content)["messages"], [{"role": "user", "content": "继续"}])
        self.chat(uid, ephemeral=True, cloud_memory=True)
        self.assertNotIn(b"UNIQUE", self.calls[-1].content)

    def test_tool_allowlist_and_incomplete_stream(self):
        uid = self.add()
        for kw, reason in [({}, "tool_calls"), (dict(cloud_tools=True, enabled_tools=["safe_calculate"]), "tool_calls"),
                           (dict(cloud_tools=True), "length"), (dict(cloud_tools=True, ephemeral=True), "tool_calls")]:
            self.scripted(self.tool("write_file", {"path": "foo.txt", "content": "fail"}, reason))
            events = self.interact(uid, **kw)
            self.assertEqual(events[-1]["type"], "error")
            self.assertNotIn("approval_required", [e["type"] for e in events])
            self.assertFalse((self.workspace / "foo.txt").exists())

    def test_cloud_workspace_approved_only(self):
        uid = self.add()
        target = self.workspace / "demo.md"
        target.write_text("PRIVATE_FILE", encoding="utf8")
        for name, args in [("read_file", {"path": "demo.md"}),
                           ("write_file", {"path": "demo.md", "content": "NEW"})]:
            for decision in (False, True):
                self.calls.clear()
                self.scripted(self.tool(name, args), reply({"choices": [{"delta": {"content": "ok"}}]}, "[DONE]"))
                events = self.interact(uid, cloud_tools=True, approve=decision, approved_tools=[name],
                                       approval_mode="full_auto", workspace_dir=str(self.workspace))
                preview = next(e for e in events if e["type"] == "approval_required")
                self.assertIn("PRIVATE_FILE", preview["share_text"] + preview["diff_preview"])
                self.assertNotIn(b"PRIVATE", self.calls[0].content)
                self.assertEqual(len(self.calls), 2 if decision else 1)
                if not decision:
                    self.assertEqual(target.read_text(), "PRIVATE_FILE")
                    continue
                self.assertEqual(events[-1]["type"], "done", events)
                sent = json.loads(self.calls[-1].content)["messages"]
                self.assertEqual(sent[-1]["tool_call_id"], "op1")
                self.assertEqual(sent[-2]["tool_calls"][0]["function"]["name"], name)
                if name == "read_file":
                    self.assertEqual(preview["share_text"], sent[-1]["content"])
                else:
                    self.assertNotIn(b"PRIVATE", self.calls[-1].content)
                    self.assertTrue(events[-1]["tool_events"][0]["change_id"])
                    self.assertEqual(target.read_text(), "NEW")

    def test_stop_or_changed_memory_before_release(self):
        uid = self.add()
        m = self.h.storage.create_memory("请用中文简短回复 UNIQUE")

        async def run(stop):
            req = HarnessRequest(model=uid, cloud_consent=uid, cloud_memory=True, message="我的回复偏好是什么？")
            async for event in self.h.run_stream(req):
                if event["type"] == "approval_required":
                    if stop:
                        self.assertTrue(self.h.cancel_run(event["run_id"]))
                    else:
                        self.h.storage.update_memory(m.id, enabled=False)
                        self.assertTrue(self.h.decide_approval(event["approval_id"], approve=True))
                    self.assertFalse(self.h.decide_approval(event["approval_id"], approve=True))
            self.assertEqual(event["type"], "error")
            self.assertFalse(self.h._pending_approvals)
            self.assertFalse(self.calls)
        asyncio.run(asyncio.wait_for(run(True), 2))
        asyncio.run(asyncio.wait_for(run(False), 2))

    def test_tool_calls_bounded_and_isolated(self):
        uid = self.add()
        for limit in (1, 3):
            self.calls.clear()
            self.scripted(*(self.tool("safe_calculate", {"expression": "6*7"}) for _ in range(2)))
            events = self.chat(uid, cloud_tools=True, max_tool_calls=limit)
            self.assertEqual(events[-1]["type"], "error")
            self.assertEqual(len([e for e in events if e["type"] == "tool_event"]), 1)
            self.assertEqual(len(self.calls), 2)
            self.assertNotIn(b"search_conversation_history", self.calls[0].content)
            self.assertNotIn(b"PRIVATE", self.calls[1].content)

    def test_claude_tool_protocol(self):
        uid = self.add("claude")
        self.scripted(
            reply({"type": "content_block_start", "index": 0, "content_block": {
                       "type": "tool_use", "name": "safe_calculate", "id": "calc", "input": {}}},
                  {"type": "content_block_delta", "index": 0,
                   "delta": {"type": "input_json_delta", "partial_json": '{"expression":"7*6"}'}},
                  {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
                  {"type": "message_stop"}),
            reply({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "42"}},
                  {"type": "message_stop"}))
        events = self.chat(uid, cloud_tools=True, enabled_tools=["safe_calculate"])
        self.assertEqual(events[-1]["type"], "done", events)
        sent = json.loads(self.calls[-1].content)
        self.assertEqual(len(sent["tools"]), 1)
        self.assertIn("input_schema", sent["tools"][0])
        self.assertEqual(sent["messages"][-2]["content"][0]["input"]["expression"], "7*6")
        self.assertEqual(sent["messages"][-1]["content"][0]["tool_use_id"], "calc")
        self.assertIn("42", sent["messages"][-1]["content"][0]["content"])

    def test_stream_profiles_and_headers(self):
        for name, dest in (
            ("openai", "https://api.openai.com/v1/chat/completions"),
            ("deepseek", "https://api.deepseek.com/chat/completions"),
            ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"),
            ("claude", "https://api.anthropic.com/v1/messages"),
            ("custom", "https://gateway.example.com/v1/chat/completions"),
        ):
            uid = self.add(name, base_url="https://gateway.example.com/v1")
            events = self.chat(uid, ephemeral=True)
            self.assertEqual(events[-1]["type"], "done", events)
            self.assertEqual("".join(e["text"] for e in events if e["type"] == "text"), "已收到")
            req = self.calls[-1]
            self.assertEqual(str(req.url), dest)
            if name == "claude":
                self.assertEqual(req.headers["x-api-key"], self.profile["api_key"])
                self.assertNotIn("Authorization", req.headers)
            else:
                self.assertEqual(req.headers["Authorization"], "Bearer " + self.profile["api_key"])
            self.assertNotIn(self.profile["api_key"].encode(), req.content)
        self.assertEqual(self.h.storage.list_sessions(), [])

    def test_consent_and_context_isolation(self):
        a, b = self.add(), self.add("claude")
        self.h.storage.create_memory("PRIVATE_MEMORY", category="fact", scope="global")
        local = self.h.storage.create_session("local")
        self.h.storage.add_message(local.id, "user", "PRIVATE_LOCAL")
        for args in ({"cloud_consent": None}, {"session_id": local.id}, {"attachment_ids": ["a"]},
                     {"notebook_id": "n"}, {"one_time_instruction": "PRIVATE"}):
            self.assertEqual(self.chat(a, **args)[-1]["type"], "error")
        self.assertFalse(self.calls)
        done = self.chat(a, message="你好", workspace_dir="PRIVATE_PATH", use_memory=True)[-1]
        self.assertEqual(done["type"], "done", done)
        sid = done["session_id"]
        self.assertEqual(self.h.storage.get_session(sid).trust_zone, "cloud")
        self.assertEqual(self.chat(b, session_id=sid)[-1]["type"], "error")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.chat(a, session_id=sid)[-1]["type"], "done")
        self.assertEqual(json.loads(self.calls[-1].content)["messages"], [
            {"role": "user", "content": "你好"}, {"role": "assistant", "content": "已收到"},
            {"role": "user", "content": "测试"}])
        for req in self.calls:
            self.assertNotIn(b"PRIVATE", req.content)
            self.assertNotIn(b"tools", req.content)
        self.assertEqual(self.h.storage.list_audit_runs(session_id=sid), [])
        self.assertEqual(self.client.delete("/api/cloud/"+a, headers=self.headers).status_code, 200)
        self.assertEqual(self.chat(a, session_id=sid)[-1]["type"], "error")
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(len(self.h.storage.list_messages(sid)), 4)

    def test_no_secret_echo_probe_and_errors(self):
        self.assertEqual(self.client.get("/api/cloud").status_code, 403)
        key = self.profile["api_key"]
        for url in ("http://gateway.example.org", "https://foo@example.org", "https://example.org?key=abc"):
            bad = self.client.post("/api/cloud", json={**self.profile,"provider":"custom","base_url":url},
                                   headers=self.headers)
            self.assertEqual(bad.status_code, 400)
            self.assertNotIn(key, bad.text)
        probe = self.client.post("/api/cloud/test", json=self.profile, headers=self.headers)
        self.assertTrue(probe.json()["ok"])
        self.assertEqual(json.loads(self.calls[0].content)["messages"], [{"role":"user","content":"Reply only OK."}])
        uid = self.add()
        for url in ("/api/cloud", "/api/bootstrap", "/api/models/detail"):
            self.assertNotIn(key, self.client.get(url, headers=self.headers).text)
        for code in (302,401,429,500):
            self.h.cloud.transport = httpx.MockTransport(lambda r: httpx.Response(
                code, headers={"Location": "https://other.example.com"}, text=key))
            error = self.chat(uid)[-1]
            self.assertEqual(error["type"], "error")
            self.assertIn(str(code), error["error"])
        self.h.cloud.transport = httpx.MockTransport(lambda r: reply({"error": {"message":key}}))
        self.assertEqual(self.chat(uid)[-1]["type"], "error")
        self.assertEqual(self.h.storage.list_sessions(), [])
        self.assertNotIn(key.encode(), self.h.storage.db_path.read_bytes())

    @unittest.skipUnless(sys.platform == "win32", "requires Windows DPAPI")
    def test_windows_encrypted_storage_restart_delete_and_backup(self):
        svc = self.h.cloud
        uid = svc.add(Profile(**self.profile), True)
        self.assertEqual(self.chat(uid)[-1]["type"], "done")
        file = next(svc.folder.glob("*.dpapi"))
        self.assertNotIn(self.profile["api_key"].encode(), file.read_bytes())
        _, archive, _ = create_personal_backup_zip(self.h.storage)
        self.assertNotIn(b"dpapi", archive)
        restored = CloudServices(svc.folder)
        self.assertEqual(restored.get(uid), svc.get(uid))
        restored.remove(uid)
        self.assertFalse(file.exists())

    def test_model_list_and_safe_mode(self):
        def models(req):
            self.assertEqual(req.method, "GET")
            self.assertEqual(req.url.path, "/models")
            self.assertNotIn(self.profile["api_key"], str(req.url))
            return httpx.Response(200, json={"data": [{"id": "demo"}, {"id": self.profile["api_key"]}]})
        self.h.cloud.transport = httpx.MockTransport(models)
        r = self.client.post("/api/cloud/models", headers=self.headers, json=self.profile)
        self.assertEqual(r.json(), {"models": ["demo"]})
        self.h.cloud = None
        for url in ("/api/cloud/test", "/api/cloud/models", "/api/cloud"):
            self.assertEqual(self.client.post(url, headers=self.headers, json=self.profile).status_code, 403)

    def test_local_model_cannot_reuse_cloud_and_memory_is_skipped(self):
        from christmas_eve.ollama import MOCK_MODEL_ID
        sid = self.chat(self.add())[-1]["session_id"]
        events = self.chat(MOCK_MODEL_ID, session_id=sid, cloud_consent=None)
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(self.h.storage.get_session(sid).trust_zone, "cloud")
        result = asyncio.run(self.h.extract_memories_for_turn(
            user_message="请记住我的名字", assistant_reply="好的", model=MOCK_MODEL_ID,
            session_id=sid, debounce_ms=0))
        self.assertTrue(result["skipped"])

    def test_cancellation_interrupts_blocked_stream(self):
        uid = self.add()
        async def run():
            async def wait(_):
                await asyncio.sleep(60)
            self.h.cloud.transport = httpx.MockTransport(wait)
            req = HarnessRequest(model=uid, cloud_consent=uid, message="Hi", ephemeral=True)
            async for event in self.h.run_stream(req):
                if event["type"] == "run_started":
                    asyncio.get_running_loop().call_later(0.03, self.h.cancel_run, event["run_id"])
            self.assertIn("停止", event["error"])
        asyncio.run(asyncio.wait_for(run(), 2))
