"""End-to-end through the real stack (index, models, LLM). Skipped when any part is missing."""
import pytest

chromadb = pytest.importorskip("chromadb", reason="chromadb not installed")

from src.core.rag_engine import RAGChatbot  # noqa: E402
from src.llm import get_llm  # noqa: E402

if not get_llm().configured:
    pytest.skip("LLM not configured (set OPENAI_API_KEY or LLM_BASE_URL)", allow_module_level=True)


@pytest.mark.integration
class TestRAGPipelineIntegration:
    @pytest.fixture(autouse=True)
    def setup_engine(self):
        from src.assistant.engine import get_engine

        self.engine = get_engine()
        self.wrapper = RAGChatbot()

    def test_respond_end_to_end(self, sample_queries):
        res = self.engine.respond(sample_queries["registration_msa"], use_cache=False)
        for key in ("answer", "action", "sources", "understanding", "verification", "timings"):
            assert key in res
        assert res["answer"].strip()
        assert res["timings"]["total"] > 0
        if res["action"] == "answer":
            assert res["verification"]["ok"] and res["sources"]

    def test_wrapper_answer_question(self, sample_queries):
        res = self.wrapper.answer_question(sample_queries["salary_msa"], top_k=5)
        for key in ("answer", "sources", "cache_hit", "metadata"):
            assert key in res
