"""Original spelling for display, folded keys for search, light stemming for BM25."""
import pytest

from src.normalization import light_clean_arabic, light_stem, normalize_arabic, stem_tokens
from src.pipeline.stage_02_retrieve.bm25_search import BM25Indexer


@pytest.mark.unit
class TestLightClean:
    def test_keeps_original_letters(self):
        text = "نقابة المهندسين الأردنيين في مستشفى"
        cleaned = light_clean_arabic(text)
        assert "نقابة" in cleaned and "الأردنيين" in cleaned and "مستشفى" in cleaned
        # the folded form is what the search keys use
        assert "نقابه" in normalize_arabic(text)

    def test_strips_diacritics_and_converts_digits(self):
        assert light_clean_arabic("نِقَابَة ١٣٦") == "نقابة 136"

    def test_keeps_line_breaks_so_chunker_sees_structure(self):
        text = "المادة (1)\nنص الأولى.\n\n\n\nالمادة (2)\nنص الثانية."
        cleaned = light_clean_arabic(text)
        assert cleaned.count("\n") >= 3
        assert "\n\n" in cleaned and "\n\n\n" not in cleaned

    def test_empty(self):
        assert light_clean_arabic("") == ""
        assert light_clean_arabic(None) == ""


@pytest.mark.unit
class TestLightStem:
    def test_clitics_and_plural_collapse_to_one_stem(self):
        forms = ["المهندسين", "للمهندسين", "مهندس", "المهندس"]
        stems = {light_stem(normalize_arabic(f)) for f in forms}
        assert len(stems) == 1

    def test_feminine_and_plural_endings(self):
        assert light_stem(normalize_arabic("نقابة")) == light_stem(normalize_arabic("نقابات"))

    def test_short_words_and_numbers_untouched(self):
        assert light_stem("علي") == "علي"      # would fall below 3 letters
        assert light_stem("136") == "136"
        assert light_stem("jea") == "jea"

    def test_stem_tokens_pipeline(self):
        assert stem_tokens("رسوم الاشتراك السنوي؟")[0] == "رسوم"


@pytest.mark.unit
class TestBM25WithStemming:
    def test_query_finds_chunk_despite_prefixes_and_title(self, tmp_path):
        idx = BM25Indexer(index_path=tmp_path / "bm25.pkl")
        idx.add_chunks([
            {"chunk_id": "a1", "source_id": "d1", "doc_title": "منفعة الحج",
             "text": "سقف التمويل 2500 دينار للمهندسين"},
            {"chunk_id": "b1", "source_id": "d2", "doc_title": "نظام التقاعد",
             "text": "سن التقاعد وشروط الاشتراك"},
        ])
        # "للمهندس" (with the lam prefix) must match the "للمهندسين" family
        hits = idx.search("تمويل للمهندس", top_k=3)
        assert hits and hits[0][0]["chunk_id"] == "a1"

    def test_title_words_are_searchable(self, tmp_path):
        idx = BM25Indexer(index_path=tmp_path / "bm25.pkl")
        idx.add_chunks([
            {"chunk_id": "a1", "source_id": "d1", "doc_title": "منفعة الحج", "text": "السقف 2500 دينار"},
            {"chunk_id": "b1", "source_id": "d2", "doc_title": "منفعة العمرة", "text": "السقف 750 دينار"},
        ])
        hits = idx.search("منفعة الحج", top_k=2)
        assert hits[0][0]["chunk_id"] == "a1"


@pytest.mark.unit
class TestExtractPhoneNumber:
    def test_extract_phone_numbers(self):
        from src.normalization import extract_phone_number

        # Standard 10-digit Jordanian mobile numbers
        assert extract_phone_number("رقمي 0785115632") == "0785115632"
        assert extract_phone_number("0785115632") == "0785115632"
        assert extract_phone_number("يرجى التواصل على 0791234567") == "0791234567"
        assert extract_phone_number("0778889999") == "0778889999"

        # Arabic-Indic numerals
        assert extract_phone_number("رقمي ٠٧٨٥١١٥٦٣٢") == "0785115632"

        # International and with separators
        assert extract_phone_number("+962785115632") == "0785115632"
        assert extract_phone_number("00962785115632") == "0785115632"
        assert extract_phone_number("962785115632") == "0785115632"
        assert extract_phone_number("078-511-5632") == "0785115632"
        assert extract_phone_number("07 8511 5632") == "0785115632"

        # WhatsApp session ID
        assert extract_phone_number("session_962785115632@c.us") == "0785115632"

        # Non-phones or empty
        assert extract_phone_number("") is None
        assert extract_phone_number(None) is None
        assert extract_phone_number("12345") is None
