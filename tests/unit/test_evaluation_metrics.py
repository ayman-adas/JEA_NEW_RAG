"""Unit tests for the retrieval metrics (no models, no DB, pure math)."""

import math

import pytest

from evaluation.metrics import (
    aggregate_metrics,
    average_precision,
    hit_rate_at_k,
    match_ranking_to_gold,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


class TestRecall:
    def test_full_recall(self):
        assert recall_at_k(["a", "b", "c"], {"a", "b"}, 3) == 1.0

    def test_partial_recall(self):
        assert recall_at_k(["a", "x", "y"], {"a", "b"}, 3) == 0.5

    def test_recall_respects_k(self):
        assert recall_at_k(["x", "y", "a"], {"a"}, 2) == 0.0
        assert recall_at_k(["x", "y", "a"], {"a"}, 3) == 1.0

    def test_empty_relevant_is_zero(self):
        assert recall_at_k(["a"], set(), 5) == 0.0


class TestPrecision:
    def test_precision(self):
        assert precision_at_k(["a", "b", "x"], {"a", "b"}, 3) == pytest.approx(2 / 3)

    def test_precision_empty_ranking(self):
        assert precision_at_k([], {"a"}, 3) == 0.0

    def test_precision_zero_k(self):
        assert precision_at_k(["a"], {"a"}, 0) == 0.0


class TestRankingPositions:
    def test_mrr_first_hit(self):
        assert reciprocal_rank(["a", "b"], {"a"}) == 1.0

    def test_mrr_third_hit(self):
        assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)

    def test_mrr_no_hit(self):
        assert reciprocal_rank(["x", "y"], {"a"}) == 0.0

    def test_hit_rate(self):
        assert hit_rate_at_k(["x", "a"], {"a"}, 1) == 0.0
        assert hit_rate_at_k(["x", "a"], {"a"}, 2) == 1.0


class TestAveragePrecision:
    def test_ap_perfect(self):
        assert average_precision(["a", "b"], {"a", "b"}) == 1.0

    def test_ap_interleaved(self):
        # relevant at positions 1 and 3: (1/1 + 2/3)/2
        expected = (1.0 + (2 / 3)) / 2
        assert average_precision(["a", "x", "b"], {"a", "b"}) == pytest.approx(expected)

    def test_ap_no_hits(self):
        assert average_precision(["x", "y"], {"a"}) == 0.0


class TestNDCG:
    def test_ndcg_perfect_ordering(self):
        assert ndcg_at_k(["a", "b"], {"a", "b"}, 2) == 1.0

    def test_ndcg_discounted(self):
        # single relevant at position 2: dcg = 1/log2(3); idcg = 1/log2(2) = 1
        expected = (1 / math.log2(3)) / 1.0
        assert ndcg_at_k(["x", "a"], {"a"}, 2) == pytest.approx(expected)

    def test_ndcg_no_relevant(self):
        assert ndcg_at_k(["x"], set(), 5) == 0.0


class TestMatchToGold:
    def test_parent_child_projection(self):
        retrieved = ["pdf_doc1_c1", "pdf_doc2_c5"]
        gold = ["doc1", "doc2"]
        projected, gold_set = match_ranking_to_gold(
            retrieved, gold, normalize=lambda x: x.replace("pdf_", "").split("_c")[0]
        )
        assert projected == ["doc1", "doc2"]
        assert projected[:2] == list(gold_set) or gold_set == {"doc1", "doc2"}


class TestAggregate:
    def test_aggregate_skips_unanswerable(self):
        data = [
            (["a", "b"], {"a", "b"}),   # perfect
            ([], set()),                 # unanswerable, skipped for scoring
        ]
        agg = aggregate_metrics(data, k_values=(2,))
        assert agg["n_queries"] == 2.0
        assert agg["n_scored"] == 1.0
        assert agg["recall@2"] == 1.0
        assert agg["mrr"] == 1.0

    def test_aggregate_empty(self):
        agg = aggregate_metrics([], k_values=(5,))
        assert agg == {"n_queries": 0}

    def test_aggregate_all_unanswerable(self):
        agg = aggregate_metrics([([], set())], k_values=(5,))
        assert agg["n_scored"] == 0.0
        assert "recall@5" not in agg
