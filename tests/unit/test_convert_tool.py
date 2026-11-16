"""PDF conversion (vision model) and the convert/promote CLI, with the API and the renderer mocked."""
import importlib.util
import json
from pathlib import Path

import pytest

from src.kb_ingestor import pdf_converter as conv

TOOL_PATH = Path(__file__).resolve().parents[2] / "tools" / "convert_pdfs.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("convert_pdfs", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fake_pdf(monkeypatch):
    """Pretend every PDF has ``pages`` pages; rendering returns dummy images."""
    state = {"pages": 2}

    def render(pdf_path, max_pages=None):
        n = min(state["pages"], max_pages) if max_pages else state["pages"]
        for i in range(1, n + 1):
            yield i, b"png", "image/png", ""

    monkeypatch.setattr(conv, "render_pages", render)
    monkeypatch.setattr(conv, "count_pages", lambda p: state["pages"])
    return state


@pytest.fixture
def fake_api(monkeypatch):
    calls = []
    state = {"second": None}

    def fake(image, media_type, prompt, **kwargs):
        calls.append((prompt, kwargs))
        text = "الرسوم 136 دينار منها 75 دينار"
        if prompt == conv.PROMPT_B and state["second"]:
            text = state["second"]
        return {"text": text, "stop_reason": "stop", "input_tokens": 100, "output_tokens": 20}

    monkeypatch.setattr(conv, "call_vision", fake)
    return calls, state


@pytest.mark.unit
class TestCompare:
    def test_identical_readings_are_not_flagged(self):
        text = "منفعة الحج\nسقف التمويل 2500 دينار\nمدة التقسيط 24 شهر"
        res = conv.compare_pages(text, text, "")
        assert res["flagged"] is False and res["similarity"] == 1.0

    def test_number_disagreement_is_flagged(self):
        res = conv.compare_pages("الرسوم 136 دينار منها 75 دينار رسوم طلب",
                                 "الرسوم 136 دينار منها 57 دينار رسوم طلب", "")
        assert res["flagged"] is True
        assert "75" in res["numbers_only_first_reading"] and "57" in res["numbers_only_second_reading"]

    def test_different_text_is_flagged(self):
        res = conv.compare_pages("نص أول عن الرسوم والاشتراك السنوي في النقابة",
                                 "نص مختلف تماما عن موضوع آخر لا علاقة له", "")
        assert res["flagged"] is True

    def test_a_header_line_in_another_place_is_not_a_disagreement(self):
        body = "المادة 5: يستحق العضو راتب التقاعد عند بلوغه سن الستين\nالمادة 6: الاشتراك الشهري"
        header = "نقابة المهندسين الأردنيين Jordan Engineers Association"
        res = conv.compare_pages(f"{header}\n{body}", f"{body}\n{header}", "")
        assert res["flagged"] is False

    def test_truncated_or_unreadable_output_is_flagged(self):
        assert conv.compare_pages("نص", "نص", "", stop_reason="max_tokens")["flagged"] is True
        assert conv.compare_pages("نص [غير واضح] نص", "نص [غير واضح] نص", "")["flagged"] is True

    def test_text_layer_number_differences_are_listed(self):
        native = "رسوم 57 دينار و 11 دينار و 136"
        res = conv.compare_pages("رسوم 75 دينار و 61 دينار و 136", "رسوم 75 دينار و 61 دينار و 136", native)
        assert res["flagged"] is False
        assert set(res["numbers_not_in_text_layer"]) == {"75", "61"}
        assert set(res["numbers_only_in_text_layer"]) == {"57", "11"}

    def test_arabic_indic_digits_are_compared_as_numbers(self):
        assert conv.compare_pages("السقف ٢٥٠٠ دينار", "السقف 2500 دينار", "")["flagged"] is False


@pytest.mark.unit
class TestCallVision:
    def test_openai_payload_and_reply(self, monkeypatch):
        seen = {}

        def fake_post(url, headers, payload, retries):
            seen.update(url=url, headers=headers, payload=payload)
            return {"choices": [{"message": {"content": " نص الصفحة "}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 3}}

        monkeypatch.setattr(conv, "_post_with_retries", fake_post)
        out = conv.call_vision(b"img", "image/png", "اقرأ", api_key="k", model="gpt-4o",
                               base_url="https://api.openai.com/v1/")
        assert seen["url"] == "https://api.openai.com/v1/chat/completions"
        assert seen["headers"]["Authorization"] == "Bearer k"
        content = seen["payload"]["messages"][0]["content"]
        assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
        assert out == {"text": "نص الصفحة", "stop_reason": "max_tokens", "input_tokens": 7, "output_tokens": 3}

    def test_falls_back_to_max_tokens_for_older_servers(self, monkeypatch):
        payloads = []

        def fake_post(url, headers, payload, retries):
            payloads.append(dict(payload))
            if "max_completion_tokens" in payload:
                raise RuntimeError("Vision API call failed: HTTP 400: unknown field max_completion_tokens")
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

        monkeypatch.setattr(conv, "_post_with_retries", fake_post)
        out = conv.call_vision(b"img", "image/png", "p", api_key="", model="qwen-vl", base_url="http://local:8000/v1")
        assert out["text"] == "ok" and "max_tokens" in payloads[-1]

    def test_local_server_gets_no_auth_header(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(conv, "_post_with_retries",
                            lambda url, headers, payload, retries: seen.update(headers=headers) or {"choices": []})
        conv.call_vision(b"img", "image/png", "p", api_key="", model="m", base_url="http://local:8000/v1")
        assert "Authorization" not in seen["headers"]


@pytest.mark.unit
class TestConvertPdf:
    def test_writes_markdown_with_page_markers_and_review_file(self, tmp_path, fake_pdf, fake_api):
        calls, _ = fake_api
        out = tmp_path / "out"
        review = conv.convert_pdf(tmp_path / "doc.pdf", out, api_key="test", model="gpt-4o")
        md = (out / "doc.md").read_text(encoding="utf-8")
        assert "<!-- ===== Page 1 =====" in md and "<!-- ===== Page 2 =====" in md and "136" in md
        assert len(calls) == 4
        assert calls[0][1]["model"] == "gpt-4o"
        assert review["pages"] == 2 and review["pages_to_review"] == []
        assert json.loads((out / "doc.review.json").read_text(encoding="utf-8"))["tokens_in"] == 400

    def test_disagreeing_readings_land_on_the_review_list(self, tmp_path, fake_pdf, fake_api):
        fake_pdf["pages"] = 1
        fake_api[1]["second"] = "الرسوم 136 دينار منها 57 دينار"
        review = conv.convert_pdf(tmp_path / "doc.pdf", tmp_path / "out", api_key="test", model="m")
        assert conv.blocking_pages(review) == [1]

    def test_single_pass_makes_one_call_per_page(self, tmp_path, fake_pdf, fake_api):
        conv.convert_pdf(tmp_path / "doc.pdf", tmp_path / "out", api_key="t", model="m", second_pass=False)
        assert len(fake_api[0]) == 2

    def test_rerun_uses_the_cache_and_skips_finished_files(self, tmp_path, fake_pdf, fake_api):
        calls, _ = fake_api
        fake_pdf["pages"] = 1
        out = tmp_path / "out"
        conv.convert_pdf(tmp_path / "doc.pdf", out, api_key="t", model="m")
        assert conv.convert_pdf(tmp_path / "doc.pdf", out, api_key="t", model="m")["skipped"] is True
        (out / "doc.md").unlink()
        conv.convert_pdf(tmp_path / "doc.pdf", out, api_key="t", model="m")
        assert len(calls) == 2

    def test_max_pages(self, tmp_path, fake_pdf, fake_api):
        fake_pdf["pages"] = 3
        conv.convert_pdf(tmp_path / "doc.pdf", tmp_path / "out", api_key="t", model="m",
                         second_pass=False, max_pages=2)
        assert len(fake_api[0]) == 2

    def test_text_layer_only_differences_do_not_block(self):
        review = {"pages_to_review": [
            {"page": 1, "advisory": True, "reasons": ["numbers differ from the PDF text layer"]},
            {"page": 2, "reasons": ["the two readings disagree on numbers"]},
        ]}
        assert conv.blocking_pages(review) == [2]


@pytest.mark.unit
class TestCli:
    def _pdfs(self, tmp_path, n=1):
        for i in range(n):
            (tmp_path / f"f{i}.pdf").write_bytes(b"%PDF")

    def test_dry_run_makes_no_calls_and_needs_no_key(self, tool, tmp_path, monkeypatch, capsys):
        self._pdfs(tmp_path, 2)
        monkeypatch.setattr(tool, "count_pages", lambda p: 3)
        monkeypatch.setattr(tool, "convert_pdf", lambda *a, **k: pytest.fail("must not convert"))
        assert tool.main(["--pdf-dir", str(tmp_path), "--out-dir", str(tmp_path / "o"), "--dry-run"]) == 0
        assert "2 PDFs, 6 pages -> 12 API calls" in capsys.readouterr().out

    def test_missing_key_is_reported_not_crashed(self, tool, tmp_path, monkeypatch, capsys):
        self._pdfs(tmp_path)
        monkeypatch.setattr(tool, "_settings", lambda provider: ("", "gpt-4o", "https://api.openai.com/v1"))
        assert tool.main(["--pdf-dir", str(tmp_path), "--out-dir", str(tmp_path / "o")]) == 2
        assert "OPENAI_API_KEY" in capsys.readouterr().out

    def test_promote_copies_clean_files_and_holds_flagged_ones(self, tool, tmp_path):
        out, texts = tmp_path / "out", tmp_path / "texts"
        out.mkdir()
        texts.mkdir()
        (out / "clean.md").write_text("نص", encoding="utf-8")
        (out / "clean.review.json").write_text(json.dumps({"pages_to_review": []}), encoding="utf-8")
        (out / "bad.md").write_text("رسوم أخرى", encoding="utf-8")
        (out / "bad.review.json").write_text(
            json.dumps({"pages_to_review": [{"page": 3, "reasons": ["numbers"]}]}), encoding="utf-8")
        assert tool.promote(out, texts) == 1
        assert (texts / "clean.md").exists() and not (texts / "bad.md").exists()
        assert tool.promote(out, texts, include_flagged=True) == 0
        assert (texts / "bad.md").exists()

    def test_promote_skips_copies_of_files_already_in_the_knowledge_base(self, tool, tmp_path):
        out, texts = tmp_path / "out", tmp_path / "texts"
        out.mkdir()
        texts.mkdir()
        (texts / "نظام.md").write_text("المادة 1 الاشتراك الشهري 12 دينارا", encoding="utf-8")
        (out / "نظام (1).md").write_text("المادة 1 الاشتراك الشهري 12 دينارا", encoding="utf-8")
        assert tool.promote(out, texts) == 1
        assert not (texts / "نظام (1).md").exists()
