"""Unit tests for the keyword-anchored intent classifier.

Pure Python (no torch / model download), so these run everywhere.
"""
import pytest

from src.pipeline.stage_01_understand.intent_classifier import IntentClassifier


@pytest.mark.unit
class TestIntentClassifier:
    def setup_method(self):
        self.clf = IntentClassifier()

    def test_domain_query_gets_real_intent(self):
        res = self.clf.classify("شو سن التقاعد الإلزامي بصندوق التقاعد؟")
        assert "RETIREMENT" in res["intents"]
        assert res["confidence"] > 0.0
        assert res["matched_keywords"]

    def test_salary_query(self):
        res = self.clf.classify("بدي أشوف سلم الرواتب")
        assert "SALARY" in res["intents"]

    def test_registration_docs_query(self):
        res = self.clf.classify("شو الأوراق المطلوبة لتسجيل المهندسين الأردنيين؟")
        assert "REGISTRATION_DOCS" in res["intents"]

    def test_off_topic_is_general_with_zero_confidence(self):
        res = self.clf.classify("ما هو سعر تذكرة الطيران من عمان إلى اسطنبول اليوم؟")
        assert res["intents"] == ["GENERAL"]
        assert res["confidence"] == 0.0

    def test_empty_query_is_general(self):
        res = self.clf.classify("")
        assert res["intents"] == ["GENERAL"]
        assert res["confidence"] == 0.0

    def test_punctuation_does_not_break_matching(self):
        # The Arabic question mark must not glue onto the preceding token.
        res = self.clf.classify("قديش رسوم تقديم طلب الانتساب؟")
        assert "MEMBERSHIP" in res["intents"]

    def test_multi_intent_returns_ranked_list(self):
        res = self.clf.classify("بدي أعرف خدمات صندوق التقاعد التمويلية")
        assert len(res["intents"]) >= 2
        assert res["intents"][0] != "GENERAL"
