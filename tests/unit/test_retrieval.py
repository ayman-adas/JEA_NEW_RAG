import pytest

from src.pipeline.stage_02_retrieve.bm25_retriever import BM25Retriever
from src.pipeline.stage_02_retrieve.rrf_fusion import RRFFusion
from src.pipeline.stage_03_verify_rerank.reranker import PriorityReranker


@pytest.mark.unit
class TestRRFFusion:
    def setup_method(self):
        self.rrf = RRFFusion(k=60)

    def test_combine_two_ranked_lists(self):
        list1 = [
            {"id": "doc1", "title": "شروط الانتساب", "text": "نص 1"},
            {"id": "doc2", "title": "سلم الرواتب", "text": "نص 2"}
        ]
        list2 = [
            {"id": "doc2", "title": "سلم الرواتب", "text": "نص 2"},
            {"id": "doc3", "title": "التأمين الصحي", "text": "نص 3"}
        ]
        results = self.rrf.combine([list1, list2], top_k=10)
        assert len(results) == 3
        # doc2 appears in both lists, so its RRF score should be higher than doc1 and doc3
        assert results[0]["id"] == "doc2"
        assert "rrf_score" in results[0]

    def test_combine_empty_lists(self):
        assert self.rrf.combine([], top_k=5) == []


@pytest.mark.unit
class TestPriorityReranker:
    def setup_method(self):
        self.reranker = PriorityReranker()

    def test_apply_priority_boost(self, sample_documents):
        boosted = self.reranker.apply_priority_boost(sample_documents)
        assert len(boosted) == len(sample_documents)
        for doc in boosted:
            assert "priority_boost" in doc
            assert "final_score" in doc
            # Calibrated scale is [0, 1] (cross-encoder relevance + bounded prior).
            assert 0.0 <= doc["final_score"] <= 1.0
            assert 0.0 <= doc["similarity_score"] <= 1.0
            # Display score is a coarse 0-99 label derived from final_score.
            assert 0 <= doc["display_score"] <= 99
            # The authority prior must stay bounded so it cannot dominate relevance.
            assert doc["priority_boost"] <= PriorityReranker.MAX_AUTHORITY_PRIOR

    def test_sort_by_final_score(self):
        candidates = [
            {"id": "c1", "title": "وثيقة عامة", "cross_encoder_score": 0.20},
            {"id": "c2", "title": "قانون نقابة المهندسين", "cross_encoder_score": 0.30}
        ]
        boosted = self.reranker.apply_priority_boost(candidates)
        assert boosted[0]["id"] == "c2"

    def test_authority_prior_cannot_override_relevance(self):
        # A highly-authoritative but weakly-relevant chunk must NOT outrank a
        # strongly-relevant chunk from a generic document.
        candidates = [
            {"id": "weak_auth", "title": "قانون_نقابة_المهندسين", "cross_encoder_score": 0.20},
            {"id": "strong_rel", "title": "وثيقة عامة", "cross_encoder_score": 0.90},
        ]
        boosted = self.reranker.apply_priority_boost(candidates)
        assert boosted[0]["id"] == "strong_rel"

    def test_threshold_drops_weak_candidates(self):
        candidates = [
            {"id": "good", "cross_encoder_score": 0.80},
            {"id": "weak", "cross_encoder_score": 0.01},
        ]
        finalized = self.reranker.apply_priority_boost(candidates)
        kept = self.reranker.filter_by_threshold(finalized, min_score=0.10)
        kept_ids = {c["id"] for c in kept}
        assert "good" in kept_ids
        assert "weak" not in kept_ids

    def test_no_signal_is_not_invented(self):
        # A candidate with no calibrated signal must score 0, not a fabricated 50.
        finalized = self.reranker.apply_priority_boost([{"id": "x", "title": "وثيقة"}])
        assert finalized[0]["final_score"] == 0.0
        assert finalized[0]["similarity_score"] == 0.0


@pytest.mark.unit
class TestBM25Retriever:
    def setup_method(self):
        self.bm25 = BM25Retriever()

    def test_search_bm25_returns_list(self):
        results = self.bm25.search("شروط الانتساب", top_k=5)
        assert isinstance(results, list)
