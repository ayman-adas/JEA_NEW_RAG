"""Document status from the catalog, multi-query merge and the relevance floor."""
import pytest

from src.kb_ingestor.doc_catalog import DocCatalog, fallback_profile, make_doc_title
from src.pipeline.stage_02_retrieve.retriever_agent import RetrieverAgent
from src.pipeline.stage_02_retrieve.rrf_fusion import RRFFusion
from src.pipeline.stage_03_verify_rerank.reranker import CrossEncoderReranker


class _Catalog:
    def __init__(self, statuses):
        self.statuses = statuses

    def refresh(self):
        pass

    def status(self, source_id):
        return self.statuses.get(source_id, "current")


def _agent(dense_by_query, sparse_by_query, statuses=None):
    """A RetrieverAgent with the search branches replaced by canned results."""
    agent = RetrieverAgent.__new__(RetrieverAgent)
    agent.fusion = RRFFusion(k=60)
    agent.dense_weight = 0.5
    agent.sparse_weight = 0.5
    agent.catalog = _Catalog(statuses or {})
    agent.embed = lambda texts: [None] * len(texts)
    agent._dense_search = lambda q, k, vec: [dict(c) for c in dense_by_query.get(q, [])]
    agent._sparse_search = lambda q, k: [dict(c) for c in sparse_by_query.get(q, [])]
    return agent


def _doc(cid, source="doc_a", text="نص"):
    return {"chunk_id": cid, "text": text, "source_id": source}


@pytest.mark.unit
class TestStatusFilter:
    def test_drafts_and_superseded_are_excluded_by_default(self):
        agent = _agent(
            {"q": [_doc("a"), _doc("draft1", "doc_draft"), _doc("old1", "doc_old")]},
            {"q": [_doc("b")]},
            statuses={"doc_draft": "draft", "doc_old": "superseded"},
        )
        ids = {c["chunk_id"] for c in agent.retrieve_hybrid("q", top_k=10)}
        assert ids == {"a", "b"}

    def test_included_when_requested(self):
        agent = _agent({"q": [_doc("a"), _doc("draft1", "doc_draft")]}, {"q": []},
                       statuses={"doc_draft": "draft"})
        results = agent.retrieve_hybrid("q", top_k=10, include_inactive=True)
        assert {c["chunk_id"] for c in results} == {"a", "draft1"}
        assert next(c for c in results if c["chunk_id"] == "draft1")["status"] == "draft"

    def test_unknown_documents_count_as_current(self):
        agent = _agent({"q": [{"chunk_id": "legacy", "text": "x"}]}, {"q": []})
        assert agent.retrieve_hybrid("q", top_k=5)[0]["chunk_id"] == "legacy"


@pytest.mark.unit
class TestMultiQuery:
    def test_results_of_all_queries_are_merged(self):
        agent = _agent({"original": [_doc("from_original")], "msa": [_doc("from_msa")]}, {})
        merged = agent.retrieve_multi(["original", "msa"], top_k=10)
        assert {c["chunk_id"] for c in merged} == {"from_original", "from_msa"}

    def test_chunk_found_by_several_queries_ranks_first(self):
        agent = _agent({"original": [_doc("x"), _doc("shared")], "msa": [_doc("shared"), _doc("y")]}, {})
        merged = agent.retrieve_multi(["original", "msa"], top_k=10)
        assert merged[0]["chunk_id"] == "shared"

    def test_duplicate_and_empty_queries_are_searched_once(self):
        calls = []
        agent = _agent({}, {})
        agent._dense_search = lambda q, k, vec: calls.append(q) or []
        agent.retrieve_multi(["same", "same", "  "], top_k=5)
        assert calls == ["same"]


@pytest.mark.unit
class TestRelevanceFloor:
    def test_rerank_keeps_only_relevant_passages_in_relevance_order(self):
        reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
        reranker.min_score = 0.10
        scores = {"weak": 0.03, "relevant": 0.60, "ok": 0.20}

        reranker.model = False   # no model: relevance comes from the dense distance
        cands = [{"chunk_id": k, "text": k, "distance": 1 - v} for k, v in scores.items()]
        kept = reranker.rerank("q", cands, top_k=5)
        assert [c["chunk_id"] for c in kept] == ["relevant", "ok"]
        assert all(c["relevance_source"] == "fusion" for c in kept)

    def test_one_long_document_cannot_take_every_slot(self):
        reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
        reranker.min_score = 0.05
        reranker.model = False
        scores = {f"law{i}": 0.95 - i * 0.05 for i in range(8)}
        scores.update({"table": 0.55, "faint": 0.30})
        cands = [{"chunk_id": k, "source_id": k.rstrip("0123456789"), "text": k, "distance": 1 - v}
                 for k, v in scores.items()]
        kept = [c["chunk_id"] for c in reranker.rerank("q", cands, top_k=6)]
        assert "table" in kept and "faint" not in kept and len(kept) == 6


@pytest.mark.unit
class TestCatalogStatus:
    def _catalog(self, tmp_path, docs):
        cat = DocCatalog(tmp_path / "catalog.json")
        for sid, profile in docs.items():
            cat.upsert(sid, profile, file_name=f"{sid}.md", content_hash=sid)
        return cat

    def test_draft_superseded_and_current(self, tmp_path):
        cat = self._catalog(tmp_path, {
            "doc_old": {"title": "نظام التقاعد 2019", "series": "نظام التقاعد", "year": 2019},
            "doc_new": {"title": "نظام التقاعد 2023", "series": "نظام التقاعد", "year": 2023},
            "doc_draft": {"title": "مشروع تعديل", "series": "نظام التقاعد", "year": 2025, "is_draft": True},
            "doc_hajj": {"title": "منفعة الحج", "series": "منفعة الحج", "year": None},
        })
        assert cat.status("doc_old") == "superseded"
        assert cat.status("doc_new") == "current"       # a newer DRAFT does not supersede it
        assert cat.status("doc_draft") == "draft"
        assert cat.status("doc_hajj") == "current"
        assert cat.newer_edition("doc_old")["source_id"] == "doc_new"

    def test_manual_override_wins(self, tmp_path):
        cat = self._catalog(tmp_path, {"doc_x": {"title": "x", "is_draft": True, "status_override": "current"}})
        assert cat.status("doc_x") == "current"

    def test_catalog_persists_and_reloads(self, tmp_path):
        self._catalog(tmp_path, {"doc_a": {"title": "أ", "year": 2020, "series": "أ"}})
        again = DocCatalog(tmp_path / "catalog.json")
        assert again.get("doc_a")["title"] == "أ"
        assert again.cached_profile("doc_a", "doc_a") is None   # only LLM profiles are reused

    def test_titles_and_fallback_profile(self):
        assert make_doc_title("منفعة_الحج.pdf") == "منفعة الحج"
        assert make_doc_title("شروط-تسجيل-الاردنيين_parsed.md") == "شروط تسجيل الاردنيين"
        profile = fallback_profile("نظام_التقاعد_2023.md")
        assert profile["year"] == 2023 and profile["series"] == "نظام التقاعد"
