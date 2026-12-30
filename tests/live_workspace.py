"""Manual Ollama check with temporary sample files."""
import asyncio
import os
import sys
import tempfile
from pathlib import Path

from apps.assistant.api import app
from christmas_eve.harness import HarnessRequest


async def check(model):
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp) / "workspace"
        os.environ.update(CE_DATA_DIR=tmp, CE_WORKSPACE_DIR=str(workspace), CE_SEED_WORKSPACE="1")
        async with app.router.lifespan_context(app):
            harness = app.state.harness
            request = HarnessRequest(
                model=model, think=False, num_ctx=8192, approval_mode="suggest",
                enabled_tools=["list_files", "read_file", "write_file"],
                message="请实际依次调用 list_files 列出根目录、read_file 读取示例-本周会议记录.md、"
                        "write_file 新建验证.md 写入一条真实待办。如果写入被拒绝就停止并简短回复。",
            )
            seen = set()
            async for ev in harness.run_stream(request):
                if ev["type"] == "approval_required":
                    print("Approval:", ev["tool_name"], flush=True)
                    seen.add("approval")
                    harness.decide_approval(ev["approval_id"], approve=False)
                elif ev["type"] == "tool_event":
                    e = ev["event"]
                    print(e["name"], e["status"], e.get("reason"), str(e.get("output"))[:120], flush=True)
                    if e["status"] == "completed":
                        seen.add(e["name"])
                elif ev["type"] in ("done", "error"):
                    print(ev["type"], ev.get("status"), ev.get("message"))
                    assert ev.get("status") == "completed"
                    seen.add("done")
            assert {"done", "list_files", "read_file", "approval"} <= seen, seen
            assert not (workspace / "验证.md").exists()


if __name__ == "__main__":
    asyncio.run(check(sys.argv[1]))
