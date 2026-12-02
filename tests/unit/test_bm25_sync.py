"""Unit tests for the dense/sparse index-consistency contract (BM25 side).

These tests exercise the pure-Python BM25 indexer, so they run without chromadb,
torch or any model download.
"""
import pytest

from src.pipeline.stage_02_retrieve.bm25_search import BM25Indexer


def _chunk(cid, sid, text):
    return {"chunk_id": cid, "source_id": sid, "text": text, "file_name": sid + ".md"}


@pytest.mark.unit
class TestBM25Sync:
    def _fresh(self, tmp_path):
        return BM25Indexer(index_path=tmp_path / "bm25.pkl")

    def test_add_chunks_persists_index(self, tmp_path):
        idx = self._fresh(tmp_path)
        idx.add_chunks([
            _chunk("a1", "docA", "شروط تسجيل المهندسين"),
            _chunk("a2", "docA", "سلم رواتب المهندسين"),
        ])
        assert (tmp_path / "bm25.pkl").exists()
        assert idx.source_ids() == ["docA"]

    def test_reingest_replaces_instead_of_duplicating(self, tmp_path):
        idx = self._fresh(tmp_path)
        idx.add_chunks([_chunk("a1", "docA", "نص قديم")])
        idx.add_chunks([_chunk("a1", "docA", "نص محدث")])
        assert len(idx.corpus) == 1
        assert idx.corpus[0]["text"] == "نص محدث"

    def test_reingest_is_idempotent(self, tmp_path):
        idx = self._fresh(tmp_path)
        chunk = _chunk("a1", "docA", "نص ثابت")
        idx.add_chunks([chunk])
        idx.add_chunks([chunk])
        assert len(idx.corpus) == 1

    def test_remove_document_drops_all_its_chunks(self, tmp_path):
        idx = self._fresh(tmp_path)
        idx.add_chunks([
            _chunk("a1", "docA", "نص أ"),
            _chunk("a2", "docA", "نص ب"),
            _chunk("b1", "docB", "نص ج"),
        ])
        removed = idx.remove_document("docA")
        assert removed == 2
        assert idx.source_ids() == ["docB"]

    def test_remove_missing_document_is_noop(self, tmp_path):
        idx = self._fresh(tmp_path)
        idx.add_chunks([_chunk("a1", "docA", "نص")])
        assert idx.remove_document("missing") == 0
        assert len(idx.corpus) == 1

    def test_index_survives_reload(self, tmp_path):
        idx = self._fresh(tmp_path)
        idx.add_chunks([_chunk("a1", "docA", "شروط تسجيل المهندسين الاردنيين")])
        reloaded = BM25Indexer(index_path=tmp_path / "bm25.pkl")
        assert reloaded.source_ids() == ["docA"]
        results = reloaded.search("تسجيل")
        assert results and results[0][0]["chunk_id"] == "a1"

    def test_clear_removes_index_and_file(self, tmp_path):
        idx = self._fresh(tmp_path)
        idx.add_chunks([_chunk("a1", "docA", "نص")])
        idx.clear()
        assert idx.corpus == []
        assert not (tmp_path / "bm25.pkl").exists()
