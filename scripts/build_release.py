"""Build a source release without copying local state or traversing the workspace."""
from __future__ import annotations

import io
import zipfile
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
# Only reviewed source files belong here. Never replace this with a recursive glob.
FILES = (
    ".gitignore", "LICENSE", "README.md", "CONTRIBUTING.md", "requirements.txt",
    "index.html", "启动助手.cmd", "启动安全版.cmd", "打包发布.cmd",
    "apps/assistant/api.py", "apps/assistant/index.html",
    "christmas_eve/context.py", "christmas_eve/harness.py",
    "christmas_eve/memory.py", "christmas_eve/ollama.py",
    "christmas_eve/runtime.py", "christmas_eve/storage.py", "christmas_eve/tools.py",
    "docs/assistant.md", "scripts/build_release.py",
    "tests/__init__.py", "tests/live_workspace.py", "tests/smoke.py",
    "tests/test_harness.py", "tests/test_runtime.py", "tests/test_release.py",
)


def build(root: Path) -> Path:
    root = root.resolve(strict=True)
    output = root / "发布"
    output.mkdir(exist_ok=True)
    if output.resolve() != output:
        raise ValueError("Refusing a redirected release directory")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            src = root / name
            if src.resolve(strict=True) != src or not src.is_file():
                raise ValueError(f"Not a regular source file: {name}")
            data = src.read_bytes()
            data.decode("utf-8")  # All distributed files are plain UTF-8 text.
            if b"\x00" in data or data.startswith(b"SQLite format 3"):
                raise ValueError(f"Unexpected binary data: {name}")
            archive.writestr("Ecphory/" + name, data)
    with zipfile.ZipFile(buf) as archive:
        if archive.testzip() or archive.namelist() != ["Ecphory/" + f for f in FILES]:
            raise ValueError("Archive verification failed")
    target = output / "Ecphory.zip"
    if target.exists():
        target = output / datetime.now().strftime("Ecphory-%Y%m%d-%H%M%S.zip")
    with target.open("xb") as release:
        release.write(buf.getbuffer())
    return target


if __name__ == "__main__":
    print(build(ROOT))
