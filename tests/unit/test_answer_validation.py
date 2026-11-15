"""Answer verification, prompt grounding and answer language."""
import pytest

from src.pipeline.stage_04_answer.generator_agent import (
    ResponseGeneratorAgent,
    answer_language,
    validate_answer,
)

SOURCES = [
    {"parent_text": "منفعة الحج: سقف التمويل 2500 دينار. نسبة المرابحة 7.5%. مدة التقسيط 24 شهر.", "title": "منفعة الحج"},
    {"parent_text": "رسوم الانتساب 136 دينار.", "title": "شروط التسجيل"},
]


@pytest.mark.unit
class TestValidateAnswer:
    def test_supported_numbers_and_citations_pass(self):
        res = validate_answer("سقف التمويل 2500 دينار [المصدر 1] ومدة التقسيط 24 شهر [المصدر 1].", SOURCES)
        assert res["ok"] is True

    def test_invented_number_is_rejected(self):
        res = validate_answer("سقف التمويل 3000 دينار [المصدر 1].", SOURCES)
        assert res["ok"] is False
        assert "3000" in res["unsupported_numbers"]

    def test_citation_to_missing_source_is_rejected(self):
        res = validate_answer("الرسم 136 دينار [المصدر 7].", SOURCES)
        assert res["ok"] is False
        assert res["bad_citations"] == [7]

    def test_arabic_indic_digits_are_understood(self):
        assert validate_answer("السقف ٢٥٠٠ دينار [المصدر 1]", SOURCES)["ok"] is True

    def test_thousands_separator_and_decimals(self):
        sources = [{"text": "الحد الأعلى 25,000 دينار ونسبة 6.25%"}]
        assert validate_answer("الحد 25000 دينار ونسبة 6.25%", sources)["ok"] is True

    def test_list_numbering_and_citation_digits_are_not_numbers(self):
        answer = "1. سقف التمويل 2500 دينار [المصدر 1]\n2. المدة 24 شهر [المصدر 1]"
        assert validate_answer(answer, SOURCES)["ok"] is True

    def test_answer_without_numbers_passes(self):
        assert validate_answer("لم أتمكن من العثور على هذه المعلومة.", SOURCES)["ok"] is True

    def test_rejects_membership_prerequisite_contradiction(self):
        answer = "شروط الانتساب: 1. أن يكون متمتعاً بعضوية سارية المفعول ومسدداً اشتراكاته السنوية."
        res = validate_answer(answer, SOURCES, query="ما هي شروط الانتساب")
        assert res["ok"] is False
        assert "membership_prerequisite_contradiction" in res["contradictions"]


@pytest.mark.unit
class TestAnswerLanguage:
    def test_arabic_question_with_latin_word_is_answered_in_arabic(self):
        assert answer_language("ما هي requirements التسجيل بالنقابة؟", "mixed") == "ar"

    def test_english_question(self):
        assert answer_language("What documents are required?", "en") == "en"

    def test_pure_arabic(self):
        assert answer_language("شو الأوراق المطلوبة؟", "ar") == "ar"


@pytest.mark.unit
class TestPromptGrounding:
    def setup_method(self):
        self.agent = ResponseGeneratorAgent()

    def test_no_invented_example_facts_in_prompt(self):
        prompt, _ = self.agent.build_prompt("قديش سقف الحج؟", "قديش سقف الحج؟", SOURCES, "ar")
        for invented in ("30 ديناراً", "30 JOD", "كانون الثاني", "الطابق الثالث", "60 عاماً", "8:00"):
            assert invented not in prompt

    def test_history_is_included_for_followups(self):
        history = [
            {"role": "user", "content": "بدي أعرف عن منفعة الحج"},
            {"role": "assistant", "content": "منفعة الحج تمويل بسقف محدد."},
        ]
        prompt, _ = self.agent.build_prompt("وقديش المدة؟", "وقديش المدة؟", SOURCES, "ar", history=history)
        assert "بدي أعرف عن منفعة الحج" in prompt
        assert prompt.index("بدي أعرف") < prompt.index("وقديش المدة؟")

    def test_duplicate_sources_are_sent_once(self):
        dup = [dict(SOURCES[0], parent_id="p1"), dict(SOURCES[0], parent_id="p2", title="نسخة ثانية")]
        _, included = self.agent.build_prompt("سؤال", "سؤال", dup, "ar")
        assert len(included) == 1

    def test_partial_evidence_adds_caution(self):
        prompt, _ = self.agent.build_prompt("سؤال", "سؤال", SOURCES, "ar", partial_evidence=True)
        assert "أدلة جزئية" in prompt
        prompt_full, _ = self.agent.build_prompt("سؤال", "سؤال", SOURCES, "ar", partial_evidence=False)
        assert "أدلة جزئية" not in prompt_full

    def test_english_question_gets_english_prompt(self):
        prompt, _ = self.agent.build_prompt("What is the Hajj ceiling?", "x", SOURCES, "en")
        assert "Respond strictly in professional English" in prompt

    def test_clean_formatting_strips_escalation_metadata(self):
        from src.pipeline.stage_04_answer.generator_agent import clean_formatting
        raw = (
            "لم يُقبل تسجيل خريجي الهندسة المعمارية بنظام الثلاث سنوات.\n\n"
            "⇢ التحويل إلى: قسم القبول والتسجيل\n"
            "ما يرسل للموظف: خريج معماري من جامعة بريطانية (3 سنوات)؛ الاسم والهاتف"
        )
        cleaned = clean_formatting(raw)
        assert "التحويل إلى" not in cleaned
        assert "ما يرسل للموظف" not in cleaned
        assert "الهندسة المعمارية" in cleaned
