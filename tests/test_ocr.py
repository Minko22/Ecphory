import io
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from fpdf import FPDF
from PIL import Image, ImageDraw, ImageFont

from apps.assistant.api import app
from christmas_eve.document_export import _find_cjk_fonts
from christmas_eve.ocr import (
    OCR_CAPABILITY_NOTICE,
    clean_ocr_text,
    get_default_ocr_provider,
    ocr_image_bytes,
    ocr_pdf_bytes,
    parse_page_selection,
)


def _render_test_png(lines: list[str], width: int = 760, height: int = 240) -> bytes:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    reg_font, _ = _find_cjk_fonts()
    font = ImageFont.truetype(str(reg_font), 30) if reg_font else ImageFont.load_default()
    y = 32
    for ln in lines:
        draw.text((28, y), ln, fill=(0, 0, 0), font=font)
        y += 58
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_hybrid_pdf(scanned_png: bytes) -> bytes:
    """Create a 2-page PDF: Page 1 has rich native text, Page 2 is a pure scanned image."""
    reg_font, _ = _find_cjk_fonts()
    pdf = FPDF(format="A4")
    if reg_font:
        pdf.add_font("CJK", "", str(reg_font))
        pdf.set_font("CJK", size=14)
    else:
        pdf.set_font("Helvetica", size=14)

    # Page 1: Native text (>25 chars so OCR MUST skip this page!)
    pdf.add_page()
    pdf.multi_cell(
        0,
        9,
        "第一页原生文字内容：这是一段直接嵌入 PDF 文字层的完整通知，不需要重复进行本地 OCR 识别。编号 NATIVE_PAGE_01。",
    )

    # Page 2: Pure scanned image (zero text layer!)
    pdf.add_page()
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tf.write(scanned_png)
        tmp_path = Path(tf.name)
    try:
        pdf.image(str(tmp_path), x=15, y=25, w=175)
    finally:
        tmp_path.unlink(missing_ok=True)
    return bytes(pdf.output())


class LocalOcrTest(unittest.TestCase):
    def test_clean_ocr_text_and_page_selection(self):
        self.assertEqual(
            clean_ocr_text("Ecphory 2026 测 试 文 档\n预 算 审 批 12 ， 345 ． 67 元"),
            "Ecphory 2026 测试文档\n预算审批 12,345.67 元",
        )
        self.assertEqual(parse_page_selection("1-3, 5", 10), [1, 2, 3, 5])
        with self.assertRaises(ValueError):
            parse_page_selection("99", 5)

    def test_windows_native_ocr_image_and_hybrid_pdf_and_cancel(self):
        prov = get_default_ocr_provider()
        status = prov.get_status()
        self.assertFalse(status["requires_gpu"])
        self.assertTrue(status["local_only"])
        self.assertEqual(status["notice"], OCR_CAPABILITY_NOTICE)
        if not status["available"]:
            self.skipTest("Windows native OCR language pack unavailable on this host")

        png_bytes = _render_test_png(["学校通知 2026", "预算审批 12,345.67 元"])
        img_res = ocr_image_bytes(png_bytes, "通知截图.png", provider=prov, language=status.get("default_language") or None)
        self.assertIn("通知", img_res["text"])
        self.assertIn("2026", img_res["text"])
        self.assertIn("预算", img_res["text"])
        self.assertGreater(img_res["char_count"], 6)

        # Hybrid PDF: Page 1 native text reused without OCR; Page 2 scanned image OCR'd!
        hybrid_pdf = _make_hybrid_pdf(png_bytes)
        pdf_res = ocr_pdf_bytes(hybrid_pdf, "混合通知.pdf", provider=prov)
        self.assertEqual(pdf_res["total_pages"], 2)
        self.assertEqual(pdf_res["native_pages_reused"], 1)
        self.assertEqual(pdf_res["ocr_pages_count"], 1)
        self.assertEqual(pdf_res["pages"][0]["source"], "native")
        self.assertIn("NATIVE_PAGE_01", pdf_res["pages"][0]["text"])
        self.assertEqual(pdf_res["pages"][1]["source"], "ocr")
        self.assertIn("预算", pdf_res["pages"][1]["text"])

        # Page range selection processes ONLY page 2
        p2_only = ocr_pdf_bytes(hybrid_pdf, "混合通知.pdf", provider=prov, page_spec="2")
        self.assertEqual(p2_only["processed_pages"], [2])
        self.assertEqual(p2_only["native_pages_reused"], 0)
        self.assertEqual(p2_only["ocr_pages_count"], 1)

        # Cancellation interrupts cleanly
        cancel_ev = threading.Event()
        cancel_ev.set()
        with self.assertRaises(InterruptedError):
            ocr_pdf_bytes(hybrid_pdf, "混合通知.pdf", provider=prov, cancel_event=cancel_ev)

    def test_ocr_http_endpoints_and_attach_to_chat_and_notebook(self):
        prov = get_default_ocr_provider()
        if not prov.get_status().get("available"):
            self.skipTest("Windows native OCR unavailable")

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            ws = data_dir / "workspace"
            ws.mkdir()
            with patch.dict(os.environ, {"CE_DATA_DIR": str(data_dir), "CE_WORKSPACE_DIR": str(ws)}):
                with TestClient(app) as client:
                    token = client.get("/").headers["X-CE-Token"]
                    headers = {"X-CE-Token": token}

                    st = client.get("/api/ocr/status", headers=headers)
                    self.assertEqual(st.status_code, 200)
                    self.assertTrue(st.json()["available"])

                    nb = app.state.storage.create_notebook("扫描资料本")
                    png_bytes = _render_test_png(["微信群聊记录", "周五下午三点开会"])
                    r = client.post(
                        f"/api/ocr/image?attach_to_chat=true&notebook_id={nb.id}",
                        content=png_bytes,
                        headers={**headers, "X-CE-Filename": "chat.png"},
                    )
                    self.assertEqual(r.status_code, 200)
                    body = r.json()
                    self.assertIn("周五", body["text"])
                    self.assertIn("attachment", body)
                    self.assertIn("notebook_source", body)
                    # Pure-text attachment stored in AttachmentStore ready for pure-text LLMs!
                    self.assertEqual(body["attachment"]["kind"], "text")

    def test_issue12_ocr_text_replacement_attachment_enables_pure_text_model(self):
        import json
        import httpx

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            ws = data_dir / "workspace"
            ws.mkdir()

            def text_only_ollama(req: httpx.Request) -> httpx.Response:
                if req.url.path == "/api/tags":
                    return httpx.Response(
                        200,
                        json={"models": [{"name": "pure-text:latest", "details": {}}]},
                    )
                if req.url.path == "/api/show":
                    return httpx.Response(
                        200,
                        json={"capabilities": ["completion"], "model_info": {}},
                    )
                if req.url.path == "/api/chat":
                    payload = json.loads(req.content.decode("utf-8"))
                    blob = "\n".join(str(m.get("content", "")) for m in payload.get("messages", []))
                    reply = "已收到 OCR 文字：预算 8800 元" if "8800" in blob else "未收到文字"
                    line = json.dumps({"message": {"role": "assistant", "content": reply}, "done": True}) + "\n"
                    return httpx.Response(200, content=line.encode("utf-8"))
                return httpx.Response(404)

            with patch.dict(os.environ, {"CE_DATA_DIR": str(data_dir), "CE_WORKSPACE_DIR": str(ws)}):
                with TestClient(app) as client:
                    # Point app provider to our text-only mock Ollama transport
                    mock_client = httpx.AsyncClient(
                        transport=httpx.MockTransport(text_only_ollama),
                        base_url="http://127.0.0.1:11434",
                    )
                    app.state.provider.client = mock_client
                    app.state.harness.ollama.client = mock_client

                    token = client.get("/").headers["X-CE-Token"]
                    headers = {"X-CE-Token": token}
                    png_bytes = _render_test_png(["预算审批 8800 元"])

                    # 1. Upload raw PNG -> pure-text model rejects raw image attachment!
                    up_img = client.post(
                        "/api/attachments/parse",
                        content=png_bytes,
                        headers={**headers, "X-CE-Filename": "notice.png"},
                    )
                    self.assertEqual(up_img.status_code, 200)
                    img_att_id = up_img.json()["id"]
                    self.assertEqual(up_img.json()["kind"], "image")

                    sess = client.post(
                        "/api/sessions",
                        json={"title": "纯文本OCR替换测试", "trust_zone": "local", "model": "pure-text:latest"},
                        headers=headers,
                    ).json()
                    r_img = client.post(
                        "/api/harness/chat",
                        json={
                            "session_id": sess["id"],
                            "model": "pure-text:latest",
                            "message": "读取图片内容",
                            "attachment_ids": [img_att_id],
                        },
                        headers=headers,
                    )
                    events_img = [json.loads(line) for line in r_img.text.splitlines() if line.strip()]
                    self.assertTrue(any(e.get("type") == "error" for e in events_img))

                    # 2. Convert OCR text into pure-text replacement attachment via /api/attachments/from-text (zero re-OCR!)
                    up_ocr = client.post(
                        "/api/attachments/from-text",
                        json={
                            "filename": "notice.png",
                            "text": "预算审批 8800 元",
                            "summary": "OCR 识别文字",
                            "source_attachment_id": img_att_id,
                        },
                        headers=headers,
                    )
                    self.assertEqual(up_ocr.status_code, 200)
                    ocr_att = up_ocr.json()
                    self.assertEqual(ocr_att["kind"], "text")

                    # 3. Sending ONLY the OCR text attachment to the pure-text model SUCCEEDS!
                    r_ocr = client.post(
                        "/api/harness/chat",
                        json={
                            "session_id": sess["id"],
                            "model": "pure-text:latest",
                            "message": "请提取金额",
                            "attachment_ids": [ocr_att["id"]],
                        },
                        headers=headers,
                    )
                    events_ocr = [json.loads(line) for line in r_ocr.text.splitlines() if line.strip()]
                    done_ev = [e for e in events_ocr if e.get("type") == "done"]
                    self.assertEqual(len(done_ev), 1)
                    self.assertEqual(done_ev[0]["status"], "completed")
                    joined_deltas = "".join(
                        e.get("text", "") for e in events_ocr if e.get("type") == "text"
                    )
                    self.assertIn("8800", joined_deltas)


if __name__ == "__main__":
    unittest.main()
