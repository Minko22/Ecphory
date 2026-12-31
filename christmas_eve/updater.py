"""Safe self-updater for Ecphory with verified SQLite backup and atomic rollback."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from christmas_eve.storage import BACKUP_LOCK
from christmas_eve.version import APP_VERSION, UPDATE_REPO

GITHUB_API_BASE = "https://api.github.com"
ALLOWED_DOWNLOAD_HOSTS: frozenset[str] = frozenset(
    {
        "api.github.com",
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
    }
)

MAX_UPDATE_ZIP_BYTES = 32 * 1024 * 1024  # 32 MB download cap
MAX_UPDATE_UNCOMPRESSED_BYTES = 64 * 1024 * 1024  # 64 MB zip-bomb cap
MAX_UPDATE_FILES = 500
MAX_DB_BACKUPS = 5

# Directories and files that an update MUST NEVER create, overwrite, or delete.
PROTECTED_TOP_DIRS: frozenset[str] = frozenset(
    {
        "data",
        ".venv",
        "venv",
        ".git",
        ".tools",
        "发布",
        "__pycache__",
        ".idea",
        ".vscode",
        ".update_staging",
    }
)
PROTECTED_FILE_SUFFIXES: tuple[str, ...] = (".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3", ".env")
REQUIRED_RELEASE_FILES: frozenset[str] = frozenset(
    {
        "apps/assistant/api.py",
        "apps/assistant/index.html",
        "christmas_eve/harness.py",
        "christmas_eve/storage.py",
        "requirements.txt",
    }
)
ALLOWED_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py", ".html", ".htm", ".css", ".js", ".ts", ".json", ".md", ".txt",
        ".cmd", ".bat", ".sh", ".ps1", ".yml", ".yaml", ".toml", ".ini", ".cfg",
        ".gitignore", ".gitattributes", "",
    }
)
ALLOWED_EXACT_NAMES: frozenset[str] = frozenset(
    {
        ".gitignore",
        "LICENSE",
        "README.md",
        "CONTRIBUTING.md",
        "requirements.txt",
    }
)

_SEMVER_RE = re.compile(
    r"^\s*v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?\s*$"
)
_SHA256_BODY_RE = re.compile(r"(?:sha-?256[^\n`]*[\r\n\s`]*|sha256:)([0-9a-fA-F]{64})", re.IGNORECASE)


class UpdateCheckResult(BaseModel):
    current_version: str
    latest_version: str | None = None
    has_update: bool = False
    is_prerelease: bool = False
    release_name: str = ""
    release_notes: str = ""
    published_at: str = ""
    release_url: str = ""
    asset_name: str = ""
    asset_size: int = 0
    download_url: str = ""
    expected_sha256: str | None = None
    safe_mode: bool = False
    is_git_repo: bool = False
    managed_restart: bool = False
    repo: str = UPDATE_REPO
    message: str = ""


class UpdateApplyResult(BaseModel):
    updated: bool
    previous_version: str
    new_version: str
    files_updated: int
    dependencies_updated: bool = False
    sha256_verified: bool = False
    backup_path: str
    preserved_sessions: int = 0
    preserved_memories: int = 0
    deferred_launcher_update: bool = False
    restart_mode: str = "manual"  # "auto" | "manual"
    message: str = ""


class UpdateError(Exception):
    """User-facing recoverable error during update check or apply."""


def parse_semver(version: str) -> tuple[int, int, int, int, tuple[tuple[int, Any], ...]]:
    """
    Parse SemVer strings like 'v0.1.0-alpha', '0.2.0-beta.1', '1.0.0' into a comparable tuple.
    Stable releases sort strictly higher than pre-releases of the same core version.
    """
    m = _SEMVER_RE.match(version or "")
    if not m:
        raise ValueError(f"无法解析版本号：{version}")
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    pre_raw = m.group(4)
    if not pre_raw:
        return (major, minor, patch, 1, ())
    pre_parts: list[tuple[int, Any]] = []
    for part in pre_raw.split("."):
        if part.isdigit():
            pre_parts.append((0, int(part)))
        else:
            pre_parts.append((1, part.lower()))
    return (major, minor, patch, 0, tuple(pre_parts))


def is_newer_version(candidate: str, current: str) -> bool:
    try:
        return parse_semver(candidate) > parse_semver(current)
    except ValueError:
        return False


def format_version_tag(version: str) -> str:
    clean = (version or "").strip()
    if not clean:
        return "v0.0.0"
    return clean if clean.startswith("v") else f"v{clean}"


def extract_expected_sha256(asset: dict[str, Any], release_body: str = "") -> str | None:
    digest = str(asset.get("digest") or "").strip()
    if digest.lower().startswith("sha256:"):
        candidate = digest.split(":", 1)[1].strip()
        if re.fullmatch(r"[0-9a-fA-F]{64}", candidate):
            return candidate.lower()
    if release_body:
        m = _SHA256_BODY_RE.search(release_body)
        if m:
            return m.group(1).lower()
    return None


def _validate_download_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise UpdateError("更新下载地址必须使用 HTTPS 协议，已拒绝下载。")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_DOWNLOAD_HOSTS:
        raise UpdateError(f"更新地址主机不受信任（{host}），仅允许从官方 GitHub Release 下载。")


def _select_release_asset(release: dict[str, Any]) -> dict[str, Any] | None:
    assets = release.get("assets") or []
    zips = [
        a for a in assets
        if isinstance(a, dict)
        and str(a.get("name", "")).lower().endswith(".zip")
        and a.get("browser_download_url")
    ]
    if not zips:
        return None
    for a in zips:
        if str(a.get("name", "")).lower() == "ecphory.zip":
            return a
    for a in zips:
        if str(a.get("name", "")).lower().startswith("ecphory"):
            return a
    return zips[0]


def backup_sqlite_database(db_path: Path, *, previous_version: str, target_version: str) -> tuple[Path, int, int]:
    with BACKUP_LOCK:
        return _backup_database(db_path, previous_version, target_version)


def _backup_database(db_path: Path, previous_version: str, target_version: str) -> tuple[Path, int, int]:
    """
    Create a consistent point-in-time backup of assistant.db using SQLite's Online Backup API,
    verify its integrity with PRAGMA quick_check, and prune older backups beyond MAX_DB_BACKUPS.
    Returns (backup_path, session_count, memory_count).
    """
    db_path = Path(db_path).resolve()
    backup_dir = db_path.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    safe_prev = re.sub(r"[^0-9A-Za-z._-]", "_", previous_version)
    safe_next = re.sub(r"[^0-9A-Za-z._-]", "_", target_version)
    backup_path = backup_dir / f"assistant-pre-update-{safe_prev}-to-{safe_next}-{ts}.db"

    sessions_count = 0
    memories_count = 0

    if not db_path.exists():
        # Fresh installation where DB hasn't been created yet — create an empty marker backup safely.
        conn = sqlite3.connect(backup_path)
        conn.close()
        return backup_path, 0, 0

    src = sqlite3.connect(db_path, timeout=15.0)
    dst = sqlite3.connect(backup_path, timeout=15.0)
    try:
        src.execute("PRAGMA wal_checkpoint(PASSIVE);")
        src.backup(dst)
        dst.commit()
        check = dst.execute("PRAGMA quick_check;").fetchone()
        if not check or str(check[0]).lower() != "ok":
            raise UpdateError("升级前数据库备份完整性校验未通过，已中止升级以保护你的数据。")
        try:
            sessions_count = int(dst.execute("SELECT COUNT(*) FROM sessions").fetchone()[0])
        except sqlite3.OperationalError:
            sessions_count = 0
        try:
            memories_count = int(dst.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
        except sqlite3.OperationalError:
            memories_count = 0
    except Exception:
        dst.close()
        backup_path.unlink(missing_ok=True)
        raise
    finally:
        src.close()
        try:
            dst.close()
        except Exception:
            pass

    # Prune oldest backups beyond MAX_DB_BACKUPS.
    existing_backups = sorted(
        backup_dir.glob("assistant-pre-update-*.db"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old_file in existing_backups[MAX_DB_BACKUPS:]:
        try:
            old_file.unlink()
        except OSError:
            pass

    return backup_path, sessions_count, memories_count


def validate_and_extract_release_zip(zip_bytes: bytes) -> dict[str, bytes]:
    """
    Validate a downloaded Ecphory release ZIP in memory and return a mapping of
    safe relative paths -> UTF-8 source bytes.
    Strictly forbids writing into data/, .venv/, .git/, or any DB/binary/traversal path.
    """
    if not zip_bytes:
        raise UpdateError("下载的更新包为空。")
    if len(zip_bytes) > MAX_UPDATE_ZIP_BYTES:
        raise UpdateError(f"更新包体积超过安全上限（{MAX_UPDATE_ZIP_BYTES // (1024 * 1024)} MB）。")

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
    except zipfile.BadZipFile as exc:
        raise UpdateError("下载的文件不是有效的 ZIP 更新包。") from exc

    files: dict[str, bytes] = {}
    with zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        if not infos:
            raise UpdateError("更新包内不包含任何文件。")
        if len(infos) > MAX_UPDATE_FILES:
            raise UpdateError(f"更新包文件数超过上限（>{MAX_UPDATE_FILES}），已拒绝应用。")

        # Detect optional single common root prefix (e.g. "Ecphory/").
        raw_names = [info.filename.replace("\\", "/") for info in infos]
        first_segments = {name.split("/", 1)[0] for name in raw_names if "/" in name}
        strip_prefix = ""
        if len(first_segments) == 1 and all("/" in name for name in raw_names):
            only_root = next(iter(first_segments))
            if only_root.lower().startswith("ecphory"):
                strip_prefix = only_root + "/"

        total_uncompressed = 0
        for info in infos:
            # Reject symlinks stored in ZIP external attributes (Unix S_IFLNK = 0o120000).
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise UpdateError(f"更新包包含符号链接（{info.filename}），已拒绝应用。")

            norm = info.filename.replace("\\", "/")
            if strip_prefix and norm.startswith(strip_prefix):
                rel = norm[len(strip_prefix) :]
            else:
                rel = norm

            rel = rel.lstrip("/")
            if not rel or norm.startswith("/") or re.match(r"^[a-zA-Z]:", norm):
                raise UpdateError(f"更新包包含不安全路径（{info.filename}），已拒绝应用。")

            parts = Path(rel).parts
            if not parts or ".." in parts or "." in parts:
                raise UpdateError(f"更新包包含越界路径（{info.filename}），已拒绝应用。")

            top = parts[0].lower()
            if top in PROTECTED_TOP_DIRS:
                raise UpdateError(f"更新包尝试写入受保护目录（{parts[0]}/），已拦截以保护你的本地数据。")

            low_rel = rel.lower()
            if any(low_rel.endswith(suf) for suf in PROTECTED_FILE_SUFFIXES) or Path(rel).name.lower().startswith(".env"):
                raise UpdateError(f"更新包包含受保护数据文件（{rel}），已拦截。")

            ext = Path(rel).suffix.lower()
            name = Path(rel).name
            if ext not in ALLOWED_TEXT_EXTENSIONS and name not in ALLOWED_EXACT_NAMES:
                raise UpdateError(f"更新包包含不受支持的文件类型（{rel}），已拒绝应用。")

            total_uncompressed += max(0, info.file_size)
            if total_uncompressed > MAX_UPDATE_UNCOMPRESSED_BYTES:
                raise UpdateError("更新包解压体积超出安全上限，已拒绝应用。")

            data = zf.read(info)
            if len(data) > 4 * 1024 * 1024:
                raise UpdateError(f"更新包中单文件过大（{rel}），已拒绝应用。")
            if b"\x00" in data or data.startswith(b"SQLite format 3"):
                raise UpdateError(f"更新包包含意外的二进制或数据库内容（{rel}），已拒绝应用。")
            try:
                data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise UpdateError(f"更新包文件编码异常（{rel} 非 UTF-8 文本），已拒绝应用。") from exc

            files[rel] = data

    missing_required = sorted(REQUIRED_RELEASE_FILES - set(files))
    if missing_required:
        raise UpdateError(f"更新包不完整，缺少核心文件：{', '.join(missing_required)}。")
    return files


def _install_dependencies_if_changed(
    install_root: Path,
    new_requirements_bytes: bytes,
    *,
    python_executable: str | None = None,
) -> bool:
    old_req_path = install_root / "requirements.txt"
    old_bytes = old_req_path.read_bytes() if old_req_path.is_file() else b""
    old_lines = [ln.strip() for ln in old_bytes.decode("utf-8", errors="ignore").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    new_lines = [ln.strip() for ln in new_requirements_bytes.decode("utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if old_lines == new_lines:
        return False

    py = python_executable or sys.executable
    with tempfile.NamedTemporaryFile("wb", suffix="-requirements.txt", delete=False) as tf:
        tf.write(new_requirements_bytes)
        tmp_req = Path(tf.name)
    try:
        proc = subprocess.run(
            [py, "-m", "pip", "--disable-pip-version-check", "install", "-r", str(tmp_req)],
            cwd=str(install_root),
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
            detail = " ".join(err_tail)[:260]
            raise UpdateError(f"新版本依赖组件安装失败（程序文件未改动，聊天与记忆完好）：{detail}")
    except subprocess.TimeoutExpired as exc:
        raise UpdateError("安装新版本依赖组件超时（程序文件未改动，请检查网络后重试）。") from exc
    finally:
        tmp_req.unlink(missing_ok=True)
    return True


def apply_files_atomically(
    install_root: Path,
    files: dict[str, bytes],
    *,
    defer_running_launcher: bool = False,
) -> tuple[int, bool]:
    """
    Atomically write validated source files into install_root with automatic rollback on any error.
    Never touches protected directories (data/, .venv/, .git/, etc.).
    If defer_running_launcher is True and '启动助手.cmd' changed, stages it as '启动助手.cmd.new'
    so the currently executing Windows batch file never shifts byte offsets mid-execution.
    """
    root = install_root.resolve(strict=True)
    written_targets: list[tuple[Path, bytes | None]] = []
    updated_count = 0
    deferred_launcher = False

    try:
        for rel, new_bytes in files.items():
            target_rel = rel
            if defer_running_launcher and rel == "启动助手.cmd":
                cur_launcher = root / "启动助手.cmd"
                if cur_launcher.is_file() and cur_launcher.read_bytes() == new_bytes:
                    continue
                target_rel = "启动助手.cmd.new"
                deferred_launcher = True

            dest = (root / target_rel).resolve()
            if root not in dest.parents:
                raise UpdateError(f"拒绝写入安装目录外路径：{target_rel}")
            if dest.parts and Path(target_rel).parts[0].lower() in PROTECTED_TOP_DIRS:
                raise UpdateError(f"拒绝写入受保护目录：{target_rel}")

            old_bytes = dest.read_bytes() if dest.is_file() else None
            if old_bytes == new_bytes:
                continue

            dest.parent.mkdir(parents=True, exist_ok=True)
            written_targets.append((dest, old_bytes))

            tmp_file = dest.with_name(f".{dest.name}.ecphory-tmp-{os.getpid()}")
            try:
                tmp_file.write_bytes(new_bytes)
                os.replace(tmp_file, dest)
            finally:
                tmp_file.unlink(missing_ok=True)
            updated_count += 1
    except Exception as exc:
        # Automatic rollback of every file touched in this transaction.
        for dest, old_bytes in reversed(written_targets):
            try:
                if old_bytes is None:
                    dest.unlink(missing_ok=True)
                else:
                    dest.write_bytes(old_bytes)
            except OSError:
                pass
        if isinstance(exc, UpdateError):
            raise
        raise UpdateError(f"写入更新文件失败，已自动回滚到升级前版本：{exc}") from exc

    return updated_count, deferred_launcher


class Updater:
    """Checks GitHub Releases and performs safe, data-preserving one-click upgrades."""

    def __init__(
        self,
        *,
        install_root: Path,
        db_path: Path,
        current_version: str | None = None,
        repo: str | None = None,
        safe_mode: bool = False,
        client_factory: Any | None = None,
    ) -> None:
        self.install_root = Path(install_root).resolve()
        self.db_path = Path(db_path).resolve()
        self.current_version = format_version_tag(current_version or os.getenv("CE_CURRENT_VERSION", APP_VERSION))
        self.repo = (repo or os.getenv("CE_UPDATE_REPO", UPDATE_REPO)).strip()
        self.safe_mode = bool(safe_mode)
        self._client_factory = client_factory
        self._update_lock = asyncio.Lock()

    @property
    def is_git_repo(self) -> bool:
        return (self.install_root / ".git").exists()

    @property
    def managed_restart(self) -> bool:
        return os.getenv("CE_MANAGED_RESTART", "0") == "1"

    def _new_http_client(self, *, timeout_s: float = 15.0) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory()
        return httpx.AsyncClient(
            timeout=httpx.Timeout(connect=8.0, read=timeout_s, write=15.0, pool=8.0),
            follow_redirects=True,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": f"Ecphory-Updater/{self.current_version}",
            },
        )

    async def check_for_updates(self, *, include_prerelease: bool = True) -> UpdateCheckResult:
        url = f"{GITHUB_API_BASE}/repos/{self.repo}/releases"
        try:
            async with self._new_http_client(timeout_s=15.0) as client:
                res = await client.get(url, params={"per_page": 12})
                if res.status_code == 404:
                    raise UpdateError(f"未找到更新仓库 {self.repo} 或尚无公开版本。")
                if res.status_code == 403:
                    raise UpdateError("GitHub API 访问频次受限，请稍后再试。")
                res.raise_for_status()
                releases = res.json()
        except UpdateError:
            raise
        except httpx.HTTPError as exc:
            raise UpdateError(f"无法连接 GitHub 检查更新，请检查网络连接（{type(exc).__name__}）。") from exc
        except ValueError as exc:
            raise UpdateError("GitHub 返回的更新信息格式异常。") from exc

        if not isinstance(releases, list):
            raise UpdateError("GitHub 返回的更新列表格式异常。")

        candidates: list[tuple[tuple, dict[str, Any], dict[str, Any]]] = []
        for rel in releases:
            if not isinstance(rel, dict) or rel.get("draft"):
                continue
            if rel.get("prerelease") and not include_prerelease:
                continue
            tag = str(rel.get("tag_name") or "").strip()
            if not tag:
                continue
            try:
                sv = parse_semver(tag)
            except ValueError:
                continue
            asset = _select_release_asset(rel)
            if not asset:
                continue
            candidates.append((sv, rel, asset))

        if not candidates:
            return UpdateCheckResult(
                current_version=self.current_version,
                has_update=False,
                safe_mode=self.safe_mode,
                is_git_repo=self.is_git_repo,
                managed_restart=self.managed_restart,
                repo=self.repo,
                message="暂未发现可下载的公开版本（若仅发布测试版，请勾选「包含测试版更新」）。",
            )

        candidates.sort(key=lambda item: item[0], reverse=True)
        _, best_rel, best_asset = candidates[0]
        latest_tag = format_version_tag(str(best_rel.get("tag_name") or ""))
        body = str(best_rel.get("body") or "").strip()
        has_update = is_newer_version(latest_tag, self.current_version)
        expected_sha = extract_expected_sha256(best_asset, body)

        if has_update:
            msg = f"发现新版本 {latest_tag}（当前 {self.current_version}）。"
        elif parse_semver(latest_tag) == parse_semver(self.current_version):
            msg = f"当前已是最新版本（{self.current_version}）。"
        else:
            msg = f"当前版本（{self.current_version}）已是最新（高于远端已发布版本 {latest_tag}）。"

        return UpdateCheckResult(
            current_version=self.current_version,
            latest_version=latest_tag,
            has_update=has_update,
            is_prerelease=bool(best_rel.get("prerelease")),
            release_name=str(best_rel.get("name") or latest_tag),
            release_notes=body,
            published_at=str(best_rel.get("published_at") or ""),
            release_url=str(best_rel.get("html_url") or ""),
            asset_name=str(best_asset.get("name") or "Ecphory.zip"),
            asset_size=int(best_asset.get("size") or 0),
            download_url=str(best_asset.get("browser_download_url") or ""),
            expected_sha256=expected_sha,
            safe_mode=self.safe_mode,
            is_git_repo=self.is_git_repo,
            managed_restart=self.managed_restart,
            repo=self.repo,
            message=msg,
        )

    async def _download_release_zip(self, url: str) -> bytes:
        _validate_download_url(url)
        try:
            async with self._new_http_client(timeout_s=60.0) as client:
                async with client.stream("GET", url) as res:
                    _validate_download_url(str(res.url))
                    res.raise_for_status()
                    content_len = res.headers.get("content-length")
                    if content_len and content_len.isdigit() and int(content_len) > MAX_UPDATE_ZIP_BYTES:
                        raise UpdateError(f"更新包过大（>{MAX_UPDATE_ZIP_BYTES // (1024 * 1024)} MB），已拒绝下载。")
                    buf = bytearray()
                    async for chunk in res.aiter_bytes():
                        buf.extend(chunk)
                        if len(buf) > MAX_UPDATE_ZIP_BYTES:
                            raise UpdateError(f"更新包体积超出安全上限（>{MAX_UPDATE_ZIP_BYTES // (1024 * 1024)} MB）。")
                    return bytes(buf)
        except UpdateError:
            raise
        except httpx.HTTPError as exc:
            raise UpdateError(f"下载更新包失败，请检查网络后重试（{type(exc).__name__}）。") from exc

    async def apply_update(
        self,
        *,
        include_prerelease: bool = True,
        allow_git_overwrite: bool = False,
        install_deps: bool = True,
    ) -> UpdateApplyResult:
        if self.safe_mode:
            raise UpdateError("安全隔离模式仅用于临时演示，不允许升级程序。请用普通版（启动助手.cmd）进行升级。")
        if self.is_git_repo and not allow_git_overwrite:
            raise UpdateError("当前目录是 Git 开发仓库，覆盖升级可能影响未提交改动；请先确认覆盖或改用 git pull。")
        if self._update_lock.locked():
            raise UpdateError("正在执行升级任务，请稍候完成后再试。")

        async with self._update_lock:
            check = await self.check_for_updates(include_prerelease=include_prerelease)
            if not check.has_update or not check.download_url or not check.latest_version:
                raise UpdateError(check.message or "当前已是最新版本，无需升级。")

            if not check.expected_sha256:
                raise UpdateError("更新包缺少 SHA-256 校验值，已停止升级。请等待发布者补齐校验信息。")

            # 1. Download ZIP over verified HTTPS hosts and verify SHA-256 integrity.
            zip_bytes = await self._download_release_zip(check.download_url)
            actual_sha = hashlib.sha256(zip_bytes).hexdigest().lower()
            if not hmac.compare_digest(actual_sha, check.expected_sha256.lower()):
                raise UpdateError("下载的更新包 SHA-256 校验不匹配，已中止升级。")

            # 2. Strictly validate every member inside ZIP (no data/, no traversal, UTF-8 text only).
            files = validate_and_extract_release_zip(zip_bytes)

            # 3. Install any newly added Python dependencies BEFORE mutating program files.
            deps_updated = False
            if install_deps and "requirements.txt" in files:
                deps_updated = await asyncio.to_thread(
                    _install_dependencies_if_changed,
                    self.install_root,
                    files["requirements.txt"],
                )

            # 4. Create verified SQLite online backup BEFORE modifying any source files.
            backup_path, sessions_cnt, memories_cnt = await asyncio.to_thread(
                backup_sqlite_database,
                self.db_path,
                previous_version=self.current_version,
                target_version=check.latest_version,
            )

            # 5. Atomically swap program files with automatic rollback on failure.
            files_updated, deferred_launcher = await asyncio.to_thread(
                apply_files_atomically,
                self.install_root,
                files,
                defer_running_launcher=self.managed_restart,
            )

            restart_mode = "auto" if self.managed_restart else "manual"
            msg = (
                f"已升级至 {check.latest_version}（完整保留 {sessions_cnt} 段对话、{memories_cnt} 条长期记忆，并已备份至 {backup_path.name}）。"
                + ("正在自动重启服务，页面将自动刷新…" if restart_mode == "auto" else "请重新启动 Ecphory 使新版本生效。")
            )
            return UpdateApplyResult(
                updated=True,
                previous_version=self.current_version,
                new_version=check.latest_version,
                files_updated=files_updated,
                dependencies_updated=deps_updated,
                sha256_verified=True,
                backup_path=str(backup_path),
                preserved_sessions=sessions_cnt,
                preserved_memories=memories_cnt,
                deferred_launcher_update=deferred_launcher,
                restart_mode=restart_mode,
                message=msg,
            )
