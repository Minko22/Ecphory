"""Local CPU OCR interface, Windows native WinRT OCR provider, and hybrid scanned-PDF OCR pipeline."""
from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pypdf import PdfReader

MAX_OCR_IMAGE_BYTES = 12 * 1024 * 1024  # 12 MB
MAX_OCR_PDF_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_OCR_PAGES_PER_RUN = 40
DEFAULT_SPARSE_TEXT_THRESHOLD = 25

OCR_CAPABILITY_NOTICE = (
    "本地 OCR 仅用于识别图片或扫描版 PDF 中的文字，不等同于完整的图片视觉理解能力（如构图、图表趋势或物体细节判断）。"
)

_CJK_CHAR = r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]"
_CJK_GAP_RE = re.compile(rf"(?<={_CJK_CHAR})[ \t]+(?={_CJK_CHAR})")
_CJK_PUNCT_GAP_RE = re.compile(rf"(?<={_CJK_CHAR})[ \t]+(?=[，。！？；：、（）《》【】])|(?<=[，。！？；：、（）《》【】])[ \t]+(?={_CJK_CHAR})")
_NUM_PUNCT_GAP_RE = re.compile(r"(?<=\d)[ \t]*([，,．.])[ \t]*(?=\d)")


def clean_ocr_text(text: str) -> str:
    """Clean Windows Chinese OCR spacing artifacts while preserving English words & line structure."""
    if not text:
        return ""
    out_lines: list[str] = []
    for raw_line in text.splitlines():
        ln = raw_line.strip()
        if not ln:
            continue
        # Remove single spaces inserted between adjacent Chinese characters by WinRT OCR
        ln = _CJK_GAP_RE.sub("", ln)
        ln = _CJK_PUNCT_GAP_RE.sub("", ln)
        # Normalize fullwidth decimal/comma inside numbers like "12 ， 345 ． 67" -> "12,345.67"
        ln = _NUM_PUNCT_GAP_RE.sub(lambda m: "," if m.group(1) in (",", "，") else ".", ln)
        ln = re.sub(r"[ \t]{2,}", " ", ln)
        out_lines.append(ln)
    return "\n".join(out_lines).strip()


def parse_page_selection(spec: str | None, total_pages: int) -> list[int]:
    """Parse 1-indexed page selection like '1-5, 8, 10-12' into sorted unique page numbers."""
    if total_pages <= 0:
        return []
    if not spec or not spec.strip() or spec.strip().lower() in ("all", "*"):
        return list(range(1, min(total_pages, MAX_OCR_PAGES_PER_RUN) + 1))

    pages: set[int] = set()
    for part in re.split(r"[,，;；\s]+", spec.strip()):
        if not part:
            continue
        if "-" in part:
            pieces = part.split("-", 1)
            if pieces[0].isdigit() and pieces[1].isdigit():
                a, b = int(pieces[0]), int(pieces[1])
                if a > b:
                    a, b = b, a
                for p in range(max(1, a), min(total_pages, b) + 1):
                    pages.add(p)
        elif part.isdigit():
            p = int(part)
            if 1 <= p <= total_pages:
                pages.add(p)
    ordered = sorted(pages)
    if not ordered:
        raise ValueError(f"页码范围无效（文档共 {total_pages} 页，示例：1-5,8）。")
    if len(ordered) > MAX_OCR_PAGES_PER_RUN:
        raise ValueError(f"单次 OCR 最多处理 {MAX_OCR_PAGES_PER_RUN} 页（当前选择了 {len(ordered)} 页），请分段指定页码范围。")
    return ordered


class OcrProvider(ABC):
    """Pluggable local OCR backend interface."""

    @abstractmethod
    def get_status(self) -> dict[str, Any]:
        """Return availability, engine details, installed languages, and plain-language guidance."""

    @abstractmethod
    def recognize_image_bytes(
        self,
        data: bytes,
        *,
        language: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Recognize text from a single raster image byte buffer."""

    def recognize_batch_images(
        self,
        images: list[bytes],
        *,
        language: str | None = None,
        cancel_event: threading.Event | None = None,
        on_page_done: Callable[[int, int], None] | None = None,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        total = len(images)
        for idx, img_bytes in enumerate(images, start=1):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("OCR 识别已取消")
            results.append(self.recognize_image_bytes(img_bytes, language=language, cancel_event=cancel_event))
            if on_page_done:
                on_page_done(idx, total)
        return results


_WINRT_STATUS_PS = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$langs = @()
foreach ($l in [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages) {
    $langs += @{ tag = $l.LanguageTag; name = $l.DisplayName }
}
@{ available = ($langs.Count -gt 0); languages = $langs } | ConvertTo-Json -Compress -Depth 4
"""

_WINRT_OCR_BATCH_PS = r"""
param([string]$LangTag = "")
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.DataWriter, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await-WinRT($winRtTask, $resultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($resultType)
    $netTask = $asTask.Invoke($null, @($winRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

$engine = $null
$usedLang = ""
if ($LangTag -and $LangTag.Trim() -ne "") {
    try {
        $langObj = New-Object Windows.Globalization.Language($LangTag.Trim())
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($langObj)
        if ($engine) { $usedLang = $LangTag.Trim() }
    } catch {}
}
if (-not $engine) {
    $avail = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
    foreach ($l in $avail) {
        if ($l.LanguageTag -like "zh*") {
            $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($l)
            if ($engine) { $usedLang = $l.LanguageTag; break }
        }
    }
    if (-not $engine -and $avail.Count -gt 0) {
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($avail[0])
        if ($engine) { $usedLang = $avail[0].LanguageTag }
    }
}
if (-not $engine) {
    @{ ok = $false; error = "Windows 系统未安装可用 OCR 语言包" } | ConvertTo-Json -Compress
    exit 0
}

$stdinText = [Console]::In.ReadToEnd()
$items = $stdinText -split "`n" | Where-Object { $_.Trim() -ne "" }
$results = @()
foreach ($b64 in $items) {
    try {
        $bytes = [Convert]::FromBase64String($b64.Trim())
        $mem = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
        $writer = New-Object Windows.Storage.Streams.DataWriter($mem)
        $writer.WriteBytes($bytes)
        $null = Await-WinRT ($writer.StoreAsync()) ([UInt32])
        $mem.Seek(0)
        $decoder = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($mem)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $softBmp = Await-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $ocrRes = Await-WinRT ($engine.RecognizeAsync($softBmp)) ([Windows.Media.Ocr.OcrResult])
        $lines = @()
        foreach ($line in $ocrRes.Lines) { $lines += $line.Text }
        $results += @{ ok = $true; language = $usedLang; text = ($lines -join "`n"); line_count = $lines.Count }
        $mem.Dispose()
    } catch {
        $results += @{ ok = $false; language = $usedLang; error = $_.Exception.Message; text = ""; line_count = 0 }
    }
}
@{ ok = $true; language = $usedLang; results = $results } | ConvertTo-Json -Compress -Depth 5
"""


class WindowsNativeOcrProvider(OcrProvider):
    """
    Zero-download, zero-GPU local OCR backed by Windows built-in Windows.Media.Ocr (WinRT).
    Uses InMemoryRandomAccessStream so user images are never written to temp files or sent online.
    """

    def __init__(self) -> None:
        self._status_cache: dict[str, Any] | None = None
        self._cache_at: float = 0.0
        self._proc_sem = threading.Semaphore(2)

    def _run_ps(self, script: str, *, stdin_text: str = "", extra_args: list[str] | None = None, timeout_s: float = 45.0) -> str:
        if sys.platform != "win32":
            raise RuntimeError("Windows 原生 OCR 仅支持 Windows 系统")
        cmd = [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            script,
        ]
        if extra_args:
            cmd.extend(extra_args)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with self._proc_sem:
            proc = subprocess.run(
                cmd,
                input=stdin_text,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                creationflags=creationflags,
                check=False,
            )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[:260]
            raise RuntimeError(f"Windows OCR 调用失败：{detail}")
        return (proc.stdout or "").strip()

    def get_status(self, *, force_refresh: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        if not force_refresh and self._status_cache is not None and (now - self._cache_at) < 300:
            return dict(self._status_cache)

        if sys.platform != "win32":
            status = {
                "available": False,
                "engine": "windows_native_ocr",
                "engine_label": "Windows 系统原生 OCR",
                "languages": [],
                "default_language": "",
                "requires_gpu": False,
                "local_only": True,
                "notice": OCR_CAPABILITY_NOTICE,
                "message": "当前非 Windows 系统，内置 Windows 原生 OCR 不可用（不影响普通聊天）。",
            }
            self._status_cache = status
            self._cache_at = now
            return dict(status)

        try:
            raw = self._run_ps(_WINRT_STATUS_PS, timeout_s=12.0)
            parsed = json.loads(raw) if raw else {}
            langs = parsed.get("languages") or []
            if isinstance(langs, dict):
                langs = [langs]
            tags = [str(l.get("tag", "")) for l in langs if isinstance(l, dict) and l.get("tag")]
            default_lang = next((t for t in tags if t.lower().startswith("zh")), tags[0] if tags else "")
            available = bool(parsed.get("available")) and bool(tags)
            status = {
                "available": available,
                "engine": "windows_native_ocr",
                "engine_label": "Windows 系统原生 OCR（纯本机 CPU）",
                "languages": langs,
                "language_tags": tags,
                "default_language": default_lang,
                "requires_gpu": False,
                "local_only": True,
                "notice": OCR_CAPABILITY_NOTICE,
                "message": (
                    f"本地 OCR 已就绪（已检测到语言：{', '.join(tags)}），完全在电脑本机 CPU 运行，不上传图片。"
                    if available
                    else "未检测到可用的 Windows OCR 语言包。请在 Windows「设置 → 时间和语言 → 语言」中安装中文语言包后再使用（不影响普通聊天）。"
                ),
            }
        except Exception as exc:
            status = {
                "available": False,
                "engine": "windows_native_ocr",
                "engine_label": "Windows 系统原生 OCR",
                "languages": [],
                "language_tags": [],
                "default_language": "",
                "requires_gpu": False,
                "local_only": True,
                "notice": OCR_CAPABILITY_NOTICE,
                "message": f"本地 OCR 暂不可用（{type(exc).__name__}），不影响普通聊天与文字文档解析。",
            }
        self._status_cache = status
        self._cache_at = now
        return dict(status)

    def recognize_image_bytes(
        self,
        data: bytes,
        *,
        language: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        batch = self.recognize_batch_images([data], language=language, cancel_event=cancel_event)
        return batch[0]

    def recognize_batch_images(
        self,
        images: list[bytes],
        *,
        language: str | None = None,
        cancel_event: threading.Event | None = None,
        on_page_done: Callable[[int, int], None] | None = None,
    ) -> list[dict[str, Any]]:
        if not images:
            return []
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("OCR 识别已取消")

        # Process in small chunks (up to 4 pages per PowerShell invocation) so cancellation & progress are responsive!
        chunk_size = 4
        out: list[dict[str, Any]] = []
        total = len(images)
        lang_clean = re.sub(r"[^A-Za-z0-9-]", "", (language or "").strip())

        for start in range(0, total, chunk_size):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("OCR 识别已取消")
            sub = images[start : start + chunk_size]
            stdin_lines = "\n".join(base64.b64encode(b).decode("ascii") for b in sub)
            script = _WINRT_OCR_BATCH_PS
            if lang_clean:
                script = script.replace('param([string]$LangTag = "")', f'$LangTag = "{lang_clean}"', 1)
            t0 = time.perf_counter()
            raw = self._run_ps(script, stdin_text=stdin_lines, timeout_s=max(25.0, len(sub) * 15.0))
            elapsed = int((time.perf_counter() - t0) * 1000)
            parsed = json.loads(raw) if raw else {}
            if not parsed.get("ok"):
                raise RuntimeError(str(parsed.get("error") or "本地 OCR 执行失败"))
            items = parsed.get("results") or []
            if isinstance(items, dict):
                items = [items]
            used_lang = str(parsed.get("language") or lang_clean or "")
            for item in items:
                if not item.get("ok"):
                    raise RuntimeError(str(item.get("error") or "图片 OCR 识别失败"))
                cleaned = clean_ocr_text(str(item.get("text") or ""))
                out.append(
                    {
                        "text": cleaned,
                        "language": str(item.get("language") or used_lang),
                        "line_count": len(cleaned.splitlines()) if cleaned else 0,
                        "duration_ms": elapsed // max(1, len(items)),
                        "engine": "windows_native_ocr",
                    }
                )
            if on_page_done:
                on_page_done(min(total, start + len(sub)), total)
        return out


# --- Hybrid Scanned PDF OCR Pipeline ---


def ocr_image_bytes(
    data: bytes,
    filename: str = "图片.png",
    *,
    provider: OcrProvider | None = None,
    language: str | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    if not data:
        raise ValueError("图片内容为空")
    if len(data) > MAX_OCR_IMAGE_BYTES:
        raise ValueError(f"图片过大（>{MAX_OCR_IMAGE_BYTES // (1024 * 1024)} MB），请缩小后重试。")

    prov = provider or get_default_ocr_provider()
    status = prov.get_status()
    if not status.get("available"):
        raise RuntimeError(status.get("message") or "本地 OCR 当前不可用")

    t0 = time.perf_counter()
    res = prov.recognize_image_bytes(data, language=language, cancel_event=cancel_event)
    total_ms = int((time.perf_counter() - t0) * 1000)
    text = res.get("text") or ""
    return {
        "filename": Path(filename).name,
        "kind": "image_ocr",
        "text": text,
        "char_count": len(text),
        "line_count": res.get("line_count", 0),
        "language": res.get("language") or status.get("default_language", ""),
        "engine": res.get("engine") or status.get("engine", ""),
        "duration_ms": total_ms,
        "notice": OCR_CAPABILITY_NOTICE,
        "summary": f"本地 OCR 识别 · {len(text)} 字（{res.get('language') or '自动语言'}）",
    }


def _render_pdf_page_png(pdf_doc: Any, page_index_0: int, *, scale: float = 2.0) -> bytes:
    page = pdf_doc[page_index_0]
    try:
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil()
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return buf.getvalue()
    finally:
        page.close()


def ocr_pdf_bytes(
    data: bytes,
    filename: str = "文档.pdf",
    *,
    provider: OcrProvider | None = None,
    page_spec: str | None = None,
    language: str | None = None,
    sparse_threshold: int = DEFAULT_SPARSE_TEXT_THRESHOLD,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """
    Hybrid PDF text + OCR extraction:
    1. Always extracts native PDF text layer first.
    2. Runs local CPU OCR ONLY on pages whose native text is missing or below sparse_threshold,
       preventing duplicate recognition on mixed text + scan PDFs.
    3. Tracks per-page source ('native' vs 'ocr'), supports page selection, progress callbacks, and cancellation.
    """
    if not data:
        raise ValueError("PDF 文件为空")
    if len(data) > MAX_OCR_PDF_BYTES:
        raise ValueError(f"PDF 文件过大（>{MAX_OCR_PDF_BYTES // (1024 * 1024)} MB），超出 OCR 安全上限。")

    t0 = time.perf_counter()
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("该 PDF 已加密，请先解除密码后再执行 OCR。")
        total_pages = len(reader.pages)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"无法读取 PDF 文件：{exc}") from exc

    selected_pages = parse_page_selection(page_spec, total_pages)
    prov = provider or get_default_ocr_provider()

    native_texts: dict[int, str] = {}
    pages_needing_ocr: list[int] = []
    for pno in selected_pages:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("PDF OCR 识别已取消")
        raw_txt = (reader.pages[pno - 1].extract_text() or "").replace("\x00", "").strip()
        native_texts[pno] = raw_txt
        if len(raw_txt) < sparse_threshold:
            pages_needing_ocr.append(pno)

    ocr_results_by_page: dict[int, dict[str, Any]] = {}
    used_language = ""
    warnings: list[str] = []

    if pages_needing_ocr:
        status = prov.get_status()
        if not status.get("available"):
            raise RuntimeError(status.get("message") or "本地 OCR 当前不可用，无法识别扫描版 PDF 页面")

        try:
            import pypdfium2 as pdfium
        except ImportError as exc:
            raise RuntimeError("缺少 PDF 渲染组件 pypdfium2，请先安装依赖后再执行扫描版 PDF OCR。") from exc

        pdf_doc = pdfium.PdfDocument(data)
        try:
            rendered_pngs: list[bytes] = []
            for idx, pno in enumerate(pages_needing_ocr, start=1):
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("PDF OCR 识别已取消")
                rendered_pngs.append(_render_pdf_page_png(pdf_doc, pno - 1, scale=2.0))
                if on_progress:
                    on_progress(
                        {
                            "stage": "rendering",
                            "done": idx,
                            "total": len(pages_needing_ocr),
                            "current_page": pno,
                        }
                    )
        finally:
            pdf_doc.close()

        def _on_ocr_chunk(done: int, total: int) -> None:
            if on_progress:
                on_progress(
                    {
                        "stage": "recognizing",
                        "done": done,
                        "total": total,
                        "current_page": pages_needing_ocr[min(done - 1, len(pages_needing_ocr) - 1)],
                    }
                )

        batch_out = prov.recognize_batch_images(
            rendered_pngs,
            language=language,
            cancel_event=cancel_event,
            on_page_done=_on_ocr_chunk,
        )
        for pno, res in zip(pages_needing_ocr, batch_out):
            ocr_results_by_page[pno] = res
            if res.get("language"):
                used_language = res["language"]

    # Assemble page-ordered output with clear page provenance
    page_records: list[dict[str, Any]] = []
    sections: list[str] = []
    native_count = 0
    ocr_count = 0

    for pno in selected_pages:
        if pno in ocr_results_by_page:
            ocr_txt = (ocr_results_by_page[pno].get("text") or "").strip()
            native_txt = native_texts.get(pno, "")
            # Combine only if sparse native text had non-overlapping header/footer info
            if ocr_txt:
                final_txt = ocr_txt
                source_kind = "ocr"
                ocr_count += 1
                header = f"## 第 {pno} 页（本地 OCR 识别）"
            elif native_txt:
                final_txt = native_txt
                source_kind = "native"
                native_count += 1
                header = f"## 第 {pno} 页（PDF 原生文字）"
            else:
                final_txt = "（本页未识别到可读文字）"
                source_kind = "ocr_empty"
                ocr_count += 1
                header = f"## 第 {pno} 页（本地 OCR 识别）"
        else:
            final_txt = native_texts.get(pno, "")
            source_kind = "native"
            native_count += 1
            header = f"## 第 {pno} 页（PDF 原生文字）"

        page_records.append(
            {
                "page": pno,
                "source": source_kind,
                "char_count": len(final_txt),
                "text": final_txt,
            }
        )
        sections.append(f"{header}\n{final_txt}")

    if total_pages > len(selected_pages):
        warnings.append(f"PDF 共 {total_pages} 页，本次处理了所选 {len(selected_pages)} 页。")

    full_text = "\n\n".join(sections).strip()
    total_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "filename": Path(filename).name,
        "kind": "pdf_ocr",
        "total_pages": total_pages,
        "processed_pages": selected_pages,
        "native_pages_reused": native_count,
        "ocr_pages_count": ocr_count,
        "language": used_language,
        "duration_ms": total_ms,
        "char_count": len(full_text),
        "text": full_text,
        "pages": page_records,
        "warnings": warnings,
        "notice": OCR_CAPABILITY_NOTICE,
        "summary": (
            f"PDF 共 {total_pages} 页 · 已处理 {len(selected_pages)} 页"
            f"（复用原生文字 {native_count} 页，本地 OCR {ocr_count} 页）"
        ),
    }


@dataclass
class OcrJob:
    id: str
    filename: str
    status: str = "running"  # running | completed | cancelled | error
    stage: str = "starting"
    done: int = 0
    total: int = 0
    current_page: int = 0
    result: dict[str, Any] | None = None
    error: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.id,
            "filename": self.filename,
            "status": self.status,
            "stage": self.stage,
            "done": self.done,
            "total": self.total,
            "current_page": self.current_page,
            "result": self.result,
            "error": self.error,
        }


class OcrJobManager:
    """Tracks async local OCR jobs so the UI can show page progress and cancel mid-run."""

    def __init__(self, provider: OcrProvider | None = None) -> None:
        self.provider = provider or get_default_ocr_provider()
        self._jobs: dict[str, OcrJob] = {}
        self._lock = threading.Lock()

    def create_job(self, filename: str) -> OcrJob:
        job = OcrJob(id=f"ocr_{uuid.uuid4().hex[:10]}", filename=filename)
        with self._lock:
            if len(self._jobs) >= 40:
                oldest = next(iter(self._jobs))
                self._jobs.pop(oldest, None)
            self._jobs[job.id] = job
        return job

    def get_job(self, job_id: str) -> OcrJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel_job(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        if not job:
            return False
        job.cancel_event.set()
        if job.status == "running":
            job.status = "cancelled"
        return True


_DEFAULT_PROVIDER: OcrProvider | None = None


def get_default_ocr_provider() -> OcrProvider:
    global _DEFAULT_PROVIDER
    if _DEFAULT_PROVIDER is None:
        _DEFAULT_PROVIDER = WindowsNativeOcrProvider()
    return _DEFAULT_PROVIDER
