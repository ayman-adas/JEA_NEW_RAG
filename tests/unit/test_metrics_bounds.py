from evaluation.metrics import aggregate_metrics, average_precision, ndcg_at_k


def test_a_document_found_in_several_chunks_is_counted_once():
    ranking = ["docA", "docA", "docA", "docB", "docA"]  # three chunks of the same document first
    assert ndcg_at_k(ranking, {"docA"}, 5) == 1.0
    assert average_precision(ranking, {"docA"}) == 1.0


def test_scores_never_exceed_one():
    m = aggregate_metrics([(["a", "a", "b", "b", "c"], {"a", "b"}), (["x", "a", "a"], {"a"})], [5])
    assert all(v <= 1.0 for k, v in m.items() if k not in ("n_queries", "n_scored"))
