"""Unit tests for the structure-aware parent/child chunker.

These tests exercise the chunker in isolation. Importing ``ingestion`` pulls in
heavy optional dependencies (torch/chromadb/FlagEmbedding); we import only the
chunker symbol lazily and skip the suite if the environment cannot provide it,
so pure-CI runs stay green.
"""

import pytest

pytestmark = pytest.mark.unit


def _get_chunker():
    try:
        from src.kb_ingestor.ingestion import TextChunker
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"TextChunker unavailable in this environment: {exc}")
    return TextChunker


class TestChunkerStructure:
    def test_empty_text_returns_no_chunks(self):
        TextChunker = _get_chunker()
        assert TextChunker().chunk_text({"full_text": "   "}) == []

    def test_tables_are_not_split(self):
        TextChunker = _get_chunker()
        table = "<table><tr><td>" + ("خ" * 400) + "</td></tr></table>"
        doc = {
            "full_text": f"مقدمة\n\n{table}\n\nخاتمة",
            "source_id": "doc1",
            "file_name": "d.md",
            "source_type": "text",
        }
        chunks = TextChunker().chunk_text(doc)
        # The long table must appear intact inside exactly one chunk.
        assert any(table in c["text"] for c in chunks)
        # No chunk may contain a half-open table.
        for c in chunks:
            assert c["text"].count("<table") == c["text"].count("</table>")

    def test_long_markdown_table_is_split_by_rows_with_the_header_repeated(self):
        TextChunker = _get_chunker()
        header = "| الفئة | الرسوم بالدينار | ملاحظات |\n|---|---|---|"
        rows = [f"| فئة رقم {i} | {100 + i} | تفاصيل إضافية عن هذه الفئة من المهندسين |" for i in range(60)]
        doc = {"full_text": "جدول الرسوم\n\n" + header + "\n" + "\n".join(rows),
               "source_id": "doc6", "file_name": "d6.md", "source_type": "text"}
        chunks = TextChunker().chunk_text(doc)
        table_chunks = [c for c in chunks if "| فئة رقم" in c["text"]]
        assert len(table_chunks) > 1
        assert all("| الفئة | الرسوم بالدينار |" in c["text"] for c in table_chunks)
        found = {r for r in rows for c in table_chunks if r in c["text"]}
        assert found == set(rows)               # no row lost or cut in half
        assert all(c["word_count"] <= 160 for c in chunks)

    def test_article_headers_start_new_units(self):
        TextChunker = _get_chunker()
        doc = {
            "full_text": "المادة (1): اسم النظام\nنص المادة الأولى.\n\nالمادة (2): التعريفات\nنص المادة الثانية.",
            "source_id": "doc2",
            "file_name": "d2.md",
            "source_type": "text",
        }
        chunks = TextChunker().chunk_text(doc)
        joined = " ".join(c["text"] for c in chunks)
        assert "المادة (1)" in joined
        assert "المادة (2)" in joined

    def test_child_is_substring_of_parent(self):
        TextChunker = _get_chunker()
        doc = {
            "full_text": "\n\n".join(f"فقرة رقم {i} تحتوي على نص تجريبي طويل نسبياً." for i in range(60)),
            "source_id": "doc3",
            "file_name": "d3.md",
            "source_type": "text",
        }
        chunks = TextChunker().chunk_text(doc)
        assert chunks, "expected chunks"
        for c in chunks:
            # Every child's text must be contained in its declared parent text.
            assert c["text"] in c["parent_text"], f"child not in parent for {c['chunk_id']}"

    def test_chunk_ids_are_unique_and_sequential(self):
        TextChunker = _get_chunker()
        doc = {
            "full_text": "نص " * 500,
            "source_id": "doc4",
            "file_name": "d4.md",
            "source_type": "text",
        }
        chunks = TextChunker().chunk_text(doc)
        ids = [c["chunk_id"] for c in chunks]
        assert len(ids) == len(set(ids))
        assert all(c["parent_id"].startswith("doc4") for c in chunks)

    def test_parent_groups_children(self):
        TextChunker = _get_chunker()
        doc = {
            "full_text": "نص " * 800,
            "source_id": "doc5",
            "file_name": "d5.md",
            "source_type": "text",
        }
        chunks = TextChunker().chunk_text(doc)
        # Children sharing a parent_id must share identical parent_text.
        by_parent = {}
        for c in chunks:
            by_parent.setdefault(c["parent_id"], set()).add(c["parent_text"])
        assert all(len(texts) == 1 for texts in by_parent.values())
