"""Cache must not serve answers from an older corpus, another language, or a stale instance."""
import pytest

from src.cache_db.kb_version import bump_kb_version, get_kb_version
from src.cache_db.semantic_cache import SemanticCache, get_cache


class _Version:
    """Stand-in for the KB version file."""

    def __init__(self):
        self.value = 1

    def __call__(self):
        return self.value


@pytest.mark.unit
class TestCacheVersioning:
    def _cache(self, tmp_path, version):
        return SemanticCache(persist_path=tmp_path / "cache.json", version_fn=version)

    def test_new_kb_version_invalidates_old_answers(self, tmp_path):
        version = _Version()
        cache = self._cache(tmp_path, version)
        cache.put("قديش سقف منفعة الحج", "2500 دينار", [], lang="ar")
        assert cache.get("قديش سقف منفعة الحج", lang="ar") is not None
        version.value = 2   # ingestion finished -> corpus changed
        assert cache.get("قديش سقف منفعة الحج", lang="ar") is None

    def test_old_entries_are_dropped_on_next_put(self, tmp_path):
        version = _Version()
        cache = self._cache(tmp_path, version)
        cache.put("سؤال قديم هنا", "إجابة قديمة", [], lang="ar")
        version.value = 2
        cache.put("سؤال جديد هنا", "إجابة جديدة", [], lang="ar")
        assert [e["answer"] for e in cache.entries] == ["إجابة جديدة"]

    def test_language_is_part_of_the_key(self, tmp_path):
        cache = self._cache(tmp_path, _Version())
        cache.put("hajj ceiling", "2500 JOD", [], lang="en")
        assert cache.get("hajj ceiling", lang="en") is not None
        assert cache.get("hajj ceiling", lang="ar") is None

    def test_sources_are_stored_slim(self, tmp_path):
        cache = self._cache(tmp_path, _Version())
        big = {"title": "t", "text": "x" * 5000, "parent_text": "y" * 5000, "final_score": 0.9}
        cache.put("سؤال طويل جدا هنا", "إجابة", [big], lang="ar")
        stored = cache.entries[0]["sources"][0]
        assert "parent_text" not in stored and len(stored["text"]) <= 300

    def test_refusals_are_never_cached(self, tmp_path):
        cache = self._cache(tmp_path, _Version())
        cache.put("سؤال", "I couldn't find that information in the guild resources.", [], lang="en")
        cache.put("سؤال", "لم أتمكن من تأكيد هذه المعلومة", [], lang="ar")
        assert cache.entries == []


@pytest.mark.unit
class TestSharedInstance:
    def test_get_cache_returns_one_instance(self):
        assert get_cache() is get_cache()


@pytest.mark.unit
class TestKbVersionFile:
    def test_bump_increments(self, tmp_path):
        path = tmp_path / "kb_version.txt"
        assert get_kb_version(path) == 0
        assert bump_kb_version(path) == 1
        assert bump_kb_version(path) == 2
        assert get_kb_version(path) == 2
