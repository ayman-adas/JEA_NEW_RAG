from src.pipeline.stage_04_answer.generator_agent import (
    drop_unsupported,
    split_statements,
    unsupported_claims,
    validate_answer,
)

SOURCE = (
    "يُدار صندوق التأمين الصحي ذاتياً بواسطة النقابة منذ عام 2006 على مبدأ التكافل. "
    "يشمل المستفيدين المهندسين وعائلاتهم والشركات الهندسية. "
    "تتوفر برامج للمهندسين الشباب بأقساط مختلفة وشروط عمرية محددة."
)


class TestUnsupportedClaims:
    def test_paraphrase_of_the_source_is_supported(self):
        answer = "**يدير النقابة صندوق التأمين الصحي ذاتياً على مبدأ التكافل [المصدر 1].**"
        assert unsupported_claims(answer, SOURCE) == []

    def test_invented_comparison_is_flagged(self):
        answer = "- يختلف هذا النظام عن النظام الحكومي الذي يغطي موظفي الدولة والمتقاعدين العسكريين [المصدر 1]."
        assert unsupported_claims(answer, SOURCE)

    def test_short_statement_is_not_judged(self):
        assert unsupported_claims("- نعم، يجوز.", SOURCE) == []

    def test_no_sources_means_no_judgement(self):
        assert unsupported_claims("- شيء غير معروف تماماً ومختلف كلياً عن كل شيء", "") == []

    def test_english_statement(self):
        src = "The fund covers engineers and their families under the health insurance programme."
        assert unsupported_claims("- The fund covers engineers and their families.", src) == []
        assert unsupported_claims("- Dental implants require a private surgeon licence abroad.", src)


class TestStatements:
    def test_markers_and_markdown_are_removed(self):
        parts = split_statements("**الجواب هنا** [المصدر 1]\n- نقطة أولى [المصدر 2]\n1. خطوة ثانية")
        assert parts == ["الجواب هنا", "نقطة أولى", "خطوة ثانية"]


class TestDropUnsupported:
    ANSWER = "**يغطي الصندوق المهندسين وعائلاتهم [المصدر 1].**\n- يختلف عن النظام الحكومي لموظفي الدولة [المصدر 1].\n- أقساط مختلفة للشباب [المصدر 1]."

    def test_bad_bullet_is_removed_and_the_rest_kept(self):
        kept = drop_unsupported(self.ANSWER, ["يختلف عن النظام الحكومي لموظفي الدولة"])
        assert kept is not None and "الحكومي" not in kept and "أقساط" in kept and kept.startswith("**")

    def test_unsupported_first_line_rejects_the_answer(self):
        assert drop_unsupported(self.ANSWER, ["يغطي الصندوق المهندسين وعائلاتهم"]) is None

    def test_empty_answer(self):
        assert drop_unsupported("", ["x"]) is None


class TestValidateAnswerReportsClaims:
    def test_result_lists_the_claims(self):
        sources = [{"text": SOURCE}]
        bad = "**نعم.**\n- يختلف هذا النظام عن النظام الحكومي الذي يغطي موظفي الدولة والمتقاعدين العسكريين [المصدر 1]."
        res = validate_answer(bad, sources)
        assert not res["ok"] and res["unsupported_claims"]
        good = "**يشمل الصندوق المهندسين وعائلاتهم [المصدر 1].**"
        assert validate_answer(good, sources)["ok"]


class TestInventedNumberInOneBullet:
    SRC = [{"text": "سقف التمويل 2500 دينار. مدة التقسيط 24 شهر. دفعة اولى دينار"}]

    def test_the_statements_holding_the_number_are_found(self):
        from src.pipeline.stage_04_answer.generator_agent import statements_with_numbers

        answer = "**السقف 2500 دينار [المصدر 1].**\n- الدفعة الأولى 1 دينار [المصدر 1].\n- مدة 24 شهر [المصدر 1]."
        assert statements_with_numbers(answer, ["1"]) == ["الدفعة الأولى 1 دينار."]
        assert statements_with_numbers(answer, []) == []

    def test_engine_keeps_the_good_lines_and_drops_the_bad_bullet(self, make_engine_for_trim):
        engine = make_engine_for_trim
        answer = "**السقف 2500 دينار [المصدر 1].**\n- الدفعة الأولى 1 دينار [المصدر 1].\n- مدة 24 شهر [المصدر 1]."
        res = engine._verify_or_retry("prompt", answer, self.SRC, "ar")
        assert res["verified"] and res.get("trimmed")
        assert "الدفعة" not in res["answer"] and "2500" in res["answer"] and "24" in res["answer"]

    def test_an_invented_number_in_the_headline_is_not_trimmed(self, make_engine_for_trim):
        res = make_engine_for_trim._verify_or_retry("prompt", "**السقف 9999 دينار [المصدر 1].**", self.SRC, "ar")
        assert res["verified"] is False


import pytest  # noqa: E402


@pytest.fixture
def make_engine_for_trim():
    from src.rag_chatbot_engine import RAGChatbotEngine

    engine = RAGChatbotEngine.__new__(RAGChatbotEngine)

    class _Gen:
        def generate(self, prompt):
            return "", False  # the retry gives nothing: the first answer is what gets trimmed

    engine.generator = _Gen()
    return engine
