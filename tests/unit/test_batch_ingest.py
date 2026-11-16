from unittest.mock import MagicMock

import pytest

from src.kb_ingestor.batch_ingest import index_texts_directory
from src.kb_ingestor.ingestion import source_id_for


class _Registry:
    def __init__(self):
        self.rows = {}

    def get_by_content_hash(self, sha):
        return next((r for r in self.rows.values() if r["content_hash"] == sha), None)

    def register_document(self, doc, path, status="active"):
        self.rows[doc["source_id"]] = {**doc, "status": status}

    def list_documents(self):
        return list(self.rows.values())

    def delete_document(self, source_id):
        self.rows.pop(source_id, None)


def _pipeline():
    pipeline = MagicMock()
    pipeline.indexer.bm25_indexer.corpus = [{"text": "x"}]
    pipeline.indexer.bm25_indexer.source_ids.return_value = []

    def ingest(path, raw, file_sha):
        return {"document": {"source_id": source_id_for(path), "content_hash": file_sha,
                             "file_name": path.name, "source_type": "text", "doc_title": path.stem},
                "indexed_count": 1}

    pipeline.ingest_text.side_effect = ingest
    return pipeline


@pytest.mark.unit
def test_renamed_file_is_indexed_under_its_new_name(tmp_path):
    registry, pipeline = _Registry(), _pipeline()
    (tmp_path / "old.md").write_text("same content", encoding="utf-8")
    assert index_texts_directory(tmp_path, pipeline, registry) == 1

    (tmp_path / "old.md").rename(tmp_path / "new.md")
    assert index_texts_directory(tmp_path, pipeline, registry) == 1
    assert set(registry.rows) == {source_id_for(tmp_path / "new.md")}

    assert index_texts_directory(tmp_path, pipeline, registry) == 0
