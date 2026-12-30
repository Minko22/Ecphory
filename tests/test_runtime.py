import unittest

import httpx
from pydantic import ValidationError

from christmas_eve.ollama import Ollama
from christmas_eve.runtime import Chat, respond


class RuntimeTest(unittest.IsolatedAsyncioTestCase):
    def test_roles(self):
        for role in ("assistant", "system"):
            with self.assertRaises(ValidationError):
                Chat(model="test", messages=[dict(role=role, content="x")])

    async def collect(self, data):
        def handler(req):
            import json
            body = json.loads(req.content)
            self.assertEqual(body["messages"][0], dict(role="system", content="policy"))
            self.assertTrue(body["stream"])
            return httpx.Response(200, text=data)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                     base_url="http://localhost") as client:
            chat = Chat(model="test", messages=[dict(role="user", content="x")])
            return [item async for item in respond(Ollama(client), chat, "policy")]

    async def test_stream(self):
        events = await self.collect('{"message":{"thinking":"private"}}\n'
                                    '{"message":{"content":"好"},"done":true,"eval_count":1}')
        self.assertEqual(events, [{"text": "好"}, {"done": True, "input_tokens": None,
                                                "output_tokens": 1}])

    async def test_interrupted(self):
        for data in ('{"error":"failed"}', '{"message":{"content":"partial"}}', "bad"):
            with self.assertRaises(ValueError):
                await self.collect(data)
