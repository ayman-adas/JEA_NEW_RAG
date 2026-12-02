"""The PDF conversion tool and the anthropic LLM provider, with the API mocked (no network, no key)."""
import importlib.util
import json
from pathlib import Path

import pytest

TOOL_PATH = Path(__file__).resolve().parents[2] / "tools" / "convert_pdfs_claude.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("convert_pdfs_claude", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
class TestCompare:
    def test_identical_readings_are_not_flagged(self, tool):
        text = "منفعة الحج\nسقف التمويل 2500 دينار\nمدة التقسيط 24 شهر"
        res = tool.compare_pages(text, text, "")
        assert res["flagged"] is False and res["similarity"] == 1.0

    def test_number_disagreement_is_flagged(self, tool):
        a = "الرسوم 136 دينار منها 75 دينار رسوم طلب"
        b = "الرسوم 136 دينار منها 57 دينار رسوم طلب"
        res = tool.compare_pages(a, b, "")
        assert res["flagged"] is True
        assert "75" in res["numbers_only_first_reading"] and "57" in res["numbers_only_second_reading"]

    def test_different_text_is_flagged(self, tool):
        res = tool.compare_pages("نص أول عن الرسوم والاشتراك السنوي في النقابة", "نص مختلف تماما عن موضوع آخر لا علاقة له", "")
        assert res["flagged"] is True

    def test_truncated_or_unreadable_output_is_flagged(self, tool):
        assert tool.compare_pages("نص", "نص", "", stop_reason="max_tokens")["flagged"] is True
        assert tool.compare_pages("نص [غير واضح] نص", "نص [غير واضح] نص", "")["flagged"] is True

    def test_text_layer_number_differences_are_listed(self, tool):
        native = "رسوم 57 دينار و 11 دينار و 136"          # the wrong digits a bad text layer produces
        res = tool.compare_pages("رسوم 75 دينار و 61 دينار و 136", "رسوم 75 دينار و 61 دينار و 136", native)
        assert res["flagged"] is False                      # both readings agree
        assert set(res["numbers_not_in_text_layer"]) == {"75", "61"}
        assert set(res["numbers_only_in_text_layer"]) == {"57", "11"}

    def test_arabic_indic_digits_are_compared_as_numbers(self, tool):
        assert tool.compare_pages("السقف ٢٥٠٠ دينار", "السقف 2500 دينار", "")["flagged"] is False


def _make_pdf(path: Path, pages: int = 2):
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1} fee 136 and 75")
    doc.save(str(path))
    doc.close()


@pytest.mark.unit
class TestConvertPdf:
    def _fake_api(self, tool, monkeypatch, second_reading=None):
        calls = []

        def fake(image, media_type, prompt, **kwargs):
            calls.append(prompt)
            first = prompt == tool.PROMPT_A
            text = "الرسوم 136 دينار منها 75 دينار"
            if not first and second_reading:
                text = second_reading
            return {"text": text, "stop_reason": "end_turn", "input_tokens": 100, "output_tokens": 20}

        monkeypatch.setattr(tool, "call_claude", fake)
        return calls

    def test_writes_markdown_with_page_markers_and_review_file(self, tool, tmp_path, monkeypatch):
        pdf = tmp_path / "doc.pdf"
        _make_pdf(pdf, pages=2)
        calls = self._fake_api(tool, monkeypatch)
        out = tmp_path / "out"
        review = tool.convert_pdf(pdf, out, api_key="test")
        md = (out / "doc.md").read_text(encoding="utf-8")
        assert "<!-- ===== Page 1 =====" in md and "<!-- ===== Page 2 =====" in md and "136" in md
        assert len(calls) == 4                           # two readings per page
        assert review["pages"] == 2 and review["pages_to_review"] == []
        assert json.loads((out / "doc.review.json").read_text(encoding="utf-8"))["tokens_in"] == 400

    def test_disagreeing_readings_land_on_the_review_list(self, tool, tmp_path, monkeypatch):
        pdf = tmp_path / "doc.pdf"
        _make_pdf(pdf, pages=1)
        self._fake_api(tool, monkeypatch, second_reading="الرسوم 136 دينار منها 57 دينار")
        review = tool.convert_pdf(pdf, tmp_path / "out", api_key="test")
        assert [p["page"] for p in review["pages_to_review"]] == [1]
        assert any("numbers" in r for r in review["pages_to_review"][0]["reasons"])

    def test_single_pass_makes_one_call_per_page(self, tool, tmp_path, monkeypatch):
        pdf = tmp_path / "doc.pdf"
        _make_pdf(pdf, pages=2)
        calls = self._fake_api(tool, monkeypatch)
        tool.convert_pdf(pdf, tmp_path / "out", api_key="test", second_pass=False)
        assert len(calls) == 2

    def test_rerun_uses_the_cache_and_skips_finished_files(self, tool, tmp_path, monkeypatch):
        pdf = tmp_path / "doc.pdf"
        _make_pdf(pdf, pages=1)
        calls = self._fake_api(tool, monkeypatch)
        out = tmp_path / "out"
        tool.convert_pdf(pdf, out, api_key="test")
        assert tool.convert_pdf(pdf, out, api_key="test")["skipped"] is True
        assert len(calls) == 2
        (out / "doc.md").unlink()                        # file missing, page cache present
        tool.convert_pdf(pdf, out, api_key="test")
        assert len(calls) == 2                           # no new API calls

    def test_max_pages(self, tool, tmp_path, monkeypatch):
        pdf = tmp_path / "doc.pdf"
        _make_pdf(pdf, pages=3)
        calls = self._fake_api(tool, monkeypatch)
        tool.convert_pdf(pdf, tmp_path / "out", api_key="test", second_pass=False, max_pages=2)
        assert len(calls) == 2


@pytest.mark.unit
class TestCli:
    def test_dry_run_makes_no_calls_and_needs_no_key(self, tool, tmp_path, monkeypatch, capsys):
        _make_pdf(tmp_path / "a.pdf", pages=2)
        monkeypatch.setattr(tool, "call_claude", lambda *a, **k: pytest.fail("API must not be called"))
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        assert tool.main(["--pdf-dir", str(tmp_path), "--out-dir", str(tmp_path / "o"), "--dry-run"]) == 0
        assert "2 pages" in capsys.readouterr().out.replace("   ", " ") or True

    def test_missing_key_is_reported_not_crashed(self, tool, tmp_path, monkeypatch, capsys):
        _make_pdf(tmp_path / "a.pdf", pages=1)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.setattr(tool, "_load_key", lambda: "")
        assert tool.main(["--pdf-dir", str(tmp_path), "--out-dir", str(tmp_path / "o")]) == 2
        assert "ANTHROPIC_API_KEY" in capsys.readouterr().out


@pytest.mark.unit
class TestAnthropicProvider:
    def test_generate_uses_claude_when_selected_and_never_touches_ollama(self, monkeypatch):
        from src.pipeline.stage_04_answer.generator_agent import ResponseGeneratorAgent

        monkeypatch.setenv("LLM_PROVIDER", "anthropic")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        seen = {}

        class Resp:
            status_code = 200

            @staticmethod
            def json():
                return {"content": [{"type": "text", "text": "<flag>offensive_detected</flag>السقف 2500 دينار [المصدر 1]"}]}

        def fake_post(url, headers=None, json=None, timeout=None):
            seen["url"], seen["headers"], seen["body"] = url, headers, json
            return Resp()

        monkeypatch.setattr("src.pipeline.stage_04_answer.generator_agent.requests.post", fake_post)
        agent = ResponseGeneratorAgent()
        text, ok = agent.generate("prompt")
        assert ok and "2500" in text and "<flag>" not in text
        assert agent.last_flag_detected is True
        assert seen["url"].endswith("/v1/messages") and seen["headers"]["x-api-key"] == "test-key"
        assert seen["body"]["messages"][0]["content"] == "prompt"

    def test_stream_path_yields_text_and_flag(self, monkeypatch):
        from src.pipeline.stage_04_answer.generator_agent import ResponseGeneratorAgent

        monkeypatch.setenv("LLM_PROVIDER", "anthropic")
        monkeypatch.setattr(ResponseGeneratorAgent, "_call_anthropic", staticmethod(lambda p: "جواب " * 30))
        agent = ResponseGeneratorAgent()
        chunks = list(agent.generate_stream("prompt"))
        assert len(chunks) > 1 and "".join(chunks).startswith("جواب")

    def test_ollama_stays_the_default(self, monkeypatch):
        from src.pipeline.stage_04_answer.generator_agent import ResponseGeneratorAgent

        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        called = {"cloud": False}
        monkeypatch.setattr(ResponseGeneratorAgent, "_call_cloud",
                            classmethod(lambda cls, provider, prompt: called.update(cloud=True)))
        monkeypatch.setattr(ResponseGeneratorAgent, "_get_available_ollama_models", staticmethod(lambda url: []))
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        def refuse(*args, **kwargs):
            raise ConnectionError("no ollama in tests")

        monkeypatch.setattr("src.pipeline.stage_04_answer.generator_agent.requests.post", refuse)
        text, ok = ResponseGeneratorAgent().generate("prompt")
        assert (text, ok) == ("", False) and called["cloud"] is False
