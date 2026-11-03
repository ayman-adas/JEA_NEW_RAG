import pytest

from src.kb_ingestor.ingestion import TextChunker
from src.pipeline.stage_04_answer.citations import best_snippet, build_citations, cited_numbers

SOURCES = [
    {"citation_index": 1, "doc_title": "منفعة الحج", "file_name": "hajj.md", "page": 1, "page_end": 1,
     "section": "سقف التمويل", "status": "current",
     "text": "# منفعة الحج\n\n- سقف التمويل لغاية (2500) دينار\n- مدة التقسيط (24) شهر"},
    {"citation_index": 2, "doc_title": "نظام التقاعد", "file_name": "pension.md", "page": 4, "page_end": 5,
     "section": "المادة (12)", "status": "superseded", "text": "المادة (12)\nيستحق المشترك راتبا تقاعديا"},
]


@pytest.mark.unit
class TestCitations:
    def test_numbers_in_order_of_first_use(self):
        assert cited_numbers("أ [المصدر 2] ب [المصدر 1][المصدر 2]") == [2, 1]
        assert cited_numbers("see [Source 3]") == [3]
        assert cited_numbers("no markers") == []

    def test_only_cited_sources_are_returned_with_their_own_numbers(self):
        cards = build_citations("السقف 2500 دينار [المصدر 1]", SOURCES)
        assert [c["n"] for c in cards] == [1]
        card = cards[0]
        assert card["title"] == "منفعة الحج" and card["page"] == 1 and card["page_end"] is None
        assert card["section"] == "سقف التمويل"

    def test_snippet_is_the_line_that_supports_the_answer(self):
        snippet = best_snippet(SOURCES[0]["text"], "مدة التقسيط 24 شهراً")
        assert "24" in snippet and "2500" not in snippet

    def test_page_range_and_status_are_kept(self):
        card = build_citations("[المصدر 2] راتب تقاعدي", SOURCES)[0]
        assert card["page"] == 4 and card["page_end"] == 5 and card["status"] == "superseded"

    def test_answer_without_markers_shows_no_sources(self):
        assert build_citations("لم أتمكن من العثور على هذه المعلومة", SOURCES) == []

    def test_each_citation_is_matched_to_the_lines_that_cite_it(self):
        source = dict(SOURCES[0], text="- سقف التمويل لغاية (2500) دينار\n- مدة التقسيط (24) شهر")
        answer = "السقف 2500 دينار [المصدر 1]\nمدة التقسيط 24 شهر [المصدر 2]"
        two = [dict(source, citation_index=1), dict(source, citation_index=2)]
        first, second = build_citations(answer, two)
        assert "2500" in first["snippet"] and "24" in second["snippet"]

    def test_list_letter_is_not_part_of_the_snippet(self):
        assert best_snippet("خ‌– في حال رفض الطلب يتم استرجاع الرسوم", "رفض الطلب").startswith("في حال")

    def test_marker_to_a_missing_source_is_ignored(self):
        assert [c["n"] for c in build_citations("[المصدر 9] [المصدر 1]", SOURCES)] == [1]


@pytest.mark.unit
class TestChunkLocation:
    DOC = (
        "<!-- ===== Page 1 ===== -->\n\n# نظام التقاعد\n\n## أحكام عامة\n\n"
        + " ".join(["كلمة"] * 120) + "\n\n"
        "<!-- ===== Page 2 ===== -->\n\nالمادة (7)\n\n" + " ".join(["نص"] * 120) + "\n\n"
        "المادة (8)\n\nنص المادة الثامنة المميز"
    )

    def _chunks(self):
        chunker = TextChunker(parent_tokens=400, parent_overlap_tokens=0, child_tokens=60, child_overlap_tokens=0)
        return chunker.chunk_text({"full_text": self.DOC, "source_id": "d1", "file_name": "تقاعد.md",
                                   "doc_title": "نظام التقاعد"})

    def test_pages_and_sections_are_recorded(self):
        chunks = self._chunks()
        assert chunks[0]["page"] == 1 and chunks[0]["section"] == "أحكام عامة"
        last = chunks[-1]
        assert last["page"] == 2 and last["section"] == "المادة (8)"

    def test_title_only_heading_is_not_a_section(self):
        assert all(c["section"] != "نظام التقاعد" for c in self._chunks())

    def test_document_without_page_markers_has_no_page(self):
        chunker = TextChunker()
        chunks = chunker.chunk_text({"full_text": "## قسم\n\nنص عادي بدون صفحات", "source_id": "d2",
                                     "file_name": "x.md"})
        assert chunks[0]["page"] == 0 and chunks[0]["section"] == "قسم"
