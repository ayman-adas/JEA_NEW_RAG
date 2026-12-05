"""Unit tests for the thread-safe semantic cache (no heavy deps required)."""
import pytest

from src.cache_db.semantic_cache import SemanticCache, cosine_similarity


@pytest.mark.unit
class TestSemanticCache:
    def _cache(self, tmp_path):
        return SemanticCache(persist_path=tmp_path / "cache.json")

    def test_exact_match_hit(self, tmp_path):
        c = self._cache(tmp_path)
        c.put("ما هي شروط التسجيل؟", "الوثائق المطلوبة...", [{"title": "x"}])
        hit = c.get("ما هي شروط التسجيل؟")
        assert hit is not None
        assert hit["answer"] == "الوثائق المطلوبة..."

    def test_empty_answer_is_not_cached(self, tmp_path):
        c = self._cache(tmp_path)
        c.put("سؤال", "", [])
        assert c.get("سؤال") is None

    def test_abstention_phrase_is_not_cached(self, tmp_path):
        c = self._cache(tmp_path)
        c.put("سؤال", "لم أتمكن من العثور على هذه المعلومة في موارد النقابة", [])
        assert c.get("سؤال") is None

    def test_session_isolation(self, tmp_path):
        c = self._cache(tmp_path)
        c.put("سؤال", "إجابة", [], session_id="session_a")
        # A different session must not see another session's cached answer.
        assert c.get("سؤال", session_id="session_b") is None
        assert c.get("سؤال", session_id="session_a") is not None
        # A request with no session must not see a session-scoped entry.
        assert c.get("سؤال") is None

    def test_invalidate_all_clears(self, tmp_path):
        c = self._cache(tmp_path)
        c.put("سؤال ١", "إجابة ١", [])
        c.put("سؤال ٢", "إجابة ٢", [])
        c.invalidate_all()
        assert c.stats()["entries"] == 0

    def test_persists_across_instances(self, tmp_path):
        c = self._cache(tmp_path)
        c.put("سؤال", "إجابة محفوظة", [])
        c2 = SemanticCache(persist_path=tmp_path / "cache.json")
        assert c2.get("سؤال") is not None

    def test_stats_reports_entries(self, tmp_path):
        c = self._cache(tmp_path)
        c.put("سؤال", "إجابة", [])
        assert c.stats()["entries"] == 1

    def test_cosine_similarity_bounds(self):
        assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
        assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
        assert cosine_similarity([], [1, 0]) == 0.0
        assert cosine_similarity([0, 0], [1, 0]) == 0.0
