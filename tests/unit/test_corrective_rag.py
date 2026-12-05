import pytest

from src.pipeline.stage_03_verify_rerank.confidence import DeterministicConfidenceEvaluator
from src.pipeline.stage_04_answer.answer_router import AnswerRouter


@pytest.mark.unit
class TestDeterministicConfidenceEvaluator:
    def test_evaluate_no_candidates(self):
        query_obj = {"intent": ["MEMBERSHIP"], "entities": {}}
        res = DeterministicConfidenceEvaluator.evaluate([], query_obj)
        assert res["decision"] == "LOW"
        assert res["score"] == 0.0
        assert res["llm_verifier_used"] is False

    def test_evaluate_high_confidence(self):
        candidates = [{"cross_encoder_score": 0.88}]
        query_obj = {"intent": ["MEMBERSHIP"]}
        res = DeterministicConfidenceEvaluator.evaluate(candidates, query_obj)
        assert res["decision"] == "HIGH"
        assert res["score"] >= 0.55

    def test_evaluate_medium_confidence(self):
        candidates = [{"cross_encoder_score": 0.40}]
        res = DeterministicConfidenceEvaluator.evaluate(candidates, {"intent": []})
        assert res["decision"] == "MEDIUM"

    def test_evaluate_low_confidence_abstains(self):
        candidates = [{"cross_encoder_score": 0.05}]
        res = DeterministicConfidenceEvaluator.evaluate(candidates, {"intent": []})
        assert res["decision"] == "LOW"

    def test_no_calibrated_signal_abstains(self):
        # A candidate carrying only an RRF score must NOT be turned into a
        # confidence — rank-based signals are not calibrated relevance.
        candidates = [{"rrf_score": 0.9}, {"rrf_score": 0.5}]
        res = DeterministicConfidenceEvaluator.evaluate(candidates, {"intent": []})
        assert res["decision"] == "LOW"
        assert res["score"] == 0.0
        assert res["reason"] == "no_calibrated_signal"

    def test_agreement_bonus_is_bounded(self):
        # Two corroborating strong candidates earn a bounded bonus, but a single
        # weak hit does not.
        strong = [{"cross_encoder_score": 0.60}, {"cross_encoder_score": 0.55}]
        lone = [{"cross_encoder_score": 0.60}]
        res_strong = DeterministicConfidenceEvaluator.evaluate(strong, {})
        res_lone = DeterministicConfidenceEvaluator.evaluate(lone, {})
        assert res_strong["score"] >= res_lone["score"]
        assert res_strong["score"] <= 1.0
        assert res_strong["signals"]["agreement_bonus"] > 0.0
        assert res_lone["signals"]["agreement_bonus"] == 0.0


@pytest.mark.unit
class TestAnswerRouter:
    def setup_method(self):
        self.router = AnswerRouter()

    def test_route_generation(self):
        query_obj = {"intent": ["MEMBERSHIP"]}
        conf_res = {"decision": "HIGH", "score": 0.85}
        res = self.router.route(query_obj, conf_res)
        assert res["route"] == "GENERATION"
        assert res["llm_required"] is True

    def test_route_medium_query_expansion(self):
        query_obj = {"intent": ["MEMBERSHIP"]}
        conf_res = {"decision": "MEDIUM", "score": 0.55}
        res = self.router.route(query_obj, conf_res)
        assert res["route"] == "QUERY_EXPANSION"
        assert res["llm_required"] is True

    def test_route_low_deterministic_fallback(self):
        query_obj = {"intent": ["MEMBERSHIP"]}
        conf_res = {"decision": "LOW", "score": 0.20}
        res = self.router.route(query_obj, conf_res)
        assert res["route"] == "DETERMINISTIC"
        assert res["llm_required"] is False
