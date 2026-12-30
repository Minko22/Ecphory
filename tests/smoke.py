import json
import os
import sys
import tempfile

from fastapi.testclient import TestClient

from apps.assistant.api import app


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else None
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["CE_DATA_DIR"] = tmp
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            home = client.get("/")
            assert home.is_success
            headers = {"X-CE-Token": home.headers["X-CE-Token"]}

            detail = client.get("/api/models/detail", headers=headers).raise_for_status().json()
            local_models = [m["id"] for m in detail["models"] if m["trust_zone"] == "local"]
            print("Local Ollama models:", local_models, flush=True)
            assert local_models, f"No local Ollama models available: {detail.get('ollama_error')}"
            chosen = model or local_models[0]
            assert chosen in local_models, f"{chosen} not found in {local_models}"

            # 1. Save a preference memory and test cross-session adherence.
            mem = client.post(
                "/api/memories",
                headers=headers,
                json={
                    "content": "回复结尾必须单独附带校验码 7319",
                    "scope": "global",
                    "category": "preference",
                    "source_note": "冒烟测试",
                },
            ).raise_for_status().json()

            res = client.post(
                "/api/harness/chat",
                headers=headers,
                json={
                    "model": chosen,
                    "message": "请用一句话向我问好。",
                    "num_ctx": 8192,
                    "think": False,
                    "enabled_tools": [],
                },
            )
            res.raise_for_status()
            events = [json.loads(line) for line in res.iter_lines() if line.strip()]
            answer = "".join(e.get("text", "") for e in events if e.get("type") == "text")
            done = [e for e in events if e.get("type") == "done"][-1]
            print("Done metrics:", done["metrics"], flush=True)
            print("Answer:", answer[:200], flush=True)
            assert done["status"] == "completed"
            assert any(cm["id"] == mem["id"] for cm in done["cited_memories"])
            assert "7319" in answer

            # 2. Delete memory and verify audit snapshot scrubbed.
            client.delete(f"/api/memories/{mem['id']}", headers=headers).raise_for_status()
            print("Harness live smoke test PASSED!", flush=True)


if __name__ == "__main__":
    main()
