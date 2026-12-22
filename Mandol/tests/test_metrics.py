"""Tests for the evaluation metrics.

Hand-computed expectations, because a metric that is merely self-consistent can
still be wrong.

Standalone runner::

    python tests/test_metrics.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mandol.query import (  # noqa: E402
    QueryScore,
    aggregate,
    headroom_capture,
    ideal_recall_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    random_recall_at_k,
    recall_at_k,
    recall_ceiling_without_filtering,
    recall_efficiency,
)

REL = {"a", "b", "c", "d"}          # |Rel| = 4


# ---------------------------------------------------------------------------
# recall / precision
# ---------------------------------------------------------------------------

def test_recall_and_precision_are_exact():
    ranked = ["a", "x", "b", "y", "c"]
    assert recall_at_k(ranked, REL, 1) == 0.25       # 1 of 4
    assert recall_at_k(ranked, REL, 3) == 0.50       # a, b
    assert recall_at_k(ranked, REL, 5) == 0.75       # a, b, c
    assert precision_at_k(ranked, REL, 2) == 0.50    # a relevant, x not
    assert precision_at_k(ranked, REL, 5) == 0.60    # 3 of 5


def test_recall_is_one_only_when_the_whole_set_is_returned():
    assert recall_at_k(["a", "b", "c", "d"], REL, 4) == 1.0
    assert recall_at_k(["a", "b", "c", "d"], REL, 3) == 0.75


def test_precision_denominator_is_k_not_results_returned():
    """Returning fewer items must not inflate precision."""
    assert precision_at_k(["a"], REL, 10) == 0.1
    assert recall_at_k(["a"], REL, 10) == 0.25


def test_no_results_scores_zero_but_not_negative():
    assert recall_at_k([], REL, 10) == 0.0
    assert precision_at_k([], REL, 10) == 0.0
    assert mrr([], REL) == 0.0


def test_duplicate_results_do_not_double_count():
    """``set`` intersection semantics: the same uid twice is one hit."""
    assert recall_at_k(["a", "a", "a"], REL, 3) == 0.25
    assert precision_at_k(["a", "a", "a"], REL, 3) == 1 / 3


def test_empty_relevance_is_vacuously_perfect():
    assert recall_at_k(["a"], set(), 5) == 1.0
    assert precision_at_k(["a"], set(), 5) == 1.0
    assert ndcg_at_k(["a"], set(), 5) == 1.0


# ---------------------------------------------------------------------------
# nDCG
# ---------------------------------------------------------------------------

def test_ndcg_ideal_ordering_is_one():
    ranked = ["a", "b", "c", "d", "x"]
    assert abs(ndcg_at_k(ranked, REL, 4) - 1.0) < 1e-12


def test_ndcg_penalises_burying_relevant_items():
    head = ["a", "b", "c", "d"]
    tail = ["x", "y", "z", "a", "b", "c", "d"]
    assert ndcg_at_k(head, REL, 7) > ndcg_at_k(tail, REL, 7)


def test_ndcg_matches_the_textbook_formula():
    """Hand-computed: relevant at ranks 1 and 3, K=4, |Rel|=4.

    DCG  = 1/log2(2) + 1/log2(4)
    IDCG = 1/log2(2) + 1/log2(3) + 1/log2(4) + 1/log2(5)   (min(K,|Rel|) = 4)
    """
    ranked = ["a", "x", "b", "y"]
    dcg = 1 / math.log2(2) + 1 / math.log2(4)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, 5))
    assert abs(ndcg_at_k(ranked, REL, 4) - dcg / idcg) < 1e-12


def test_ndcg_truncates_ideal_at_k_not_at_relevance_size():
    """With |Rel| > K the ideal DCG also stops at K."""
    big_rel = {f"r{i}" for i in range(10)}
    perfect = [f"r{i}" for i in range(3)]
    assert abs(ndcg_at_k(perfect, big_rel, 3) - 1.0) < 1e-12


def test_ndcg_is_zero_when_nothing_relevant_is_returned():
    assert ndcg_at_k(["x", "y", "z"], REL, 3) == 0.0


# ---------------------------------------------------------------------------
# MRR
# ---------------------------------------------------------------------------

def test_mrr_reads_the_first_hit():
    assert mrr(["a", "b"], REL) == 1.0
    assert mrr(["x", "b"], REL) == 0.5
    assert mrr(["x", "y", "z", "a"], REL) == 0.25
    assert mrr(["x", "y"], REL) == 0.0


# ---------------------------------------------------------------------------
# the no-filter ceiling
# ---------------------------------------------------------------------------

def test_ceiling_is_min_k_over_relevance():
    assert recall_ceiling_without_filtering(gt_size=4, universe_size=100, k=1) == 0.25
    assert recall_ceiling_without_filtering(gt_size=4, universe_size=100, k=4) == 1.0
    assert recall_ceiling_without_filtering(gt_size=4, universe_size=100, k=50) == 1.0


def test_ceiling_shows_the_structural_gap():
    """The number that motivates the enhancement, from the real query set.

    ``attr-01`` has |GT| = 114 over a 1 390-unit universe.  A system that cannot
    express the condition tops out at 10/114 = 8.8 % at K=10.
    """
    ceiling = recall_ceiling_without_filtering(gt_size=114, universe_size=1390, k=10)
    assert abs(ceiling - 10 / 114) < 1e-12
    assert ceiling < 0.09


def test_ceiling_of_empty_relevance_is_one():
    assert recall_ceiling_without_filtering(0, 1390, 10) == 1.0


def test_ideal_recall_is_the_k_imposed_ceiling():
    """ideal == min(k,|GT|)/|GT|: a property of k and |GT| only."""
    assert ideal_recall_at_k(gt_size=4, k=1) == 0.25
    assert ideal_recall_at_k(gt_size=4, k=4) == 1.0
    assert ideal_recall_at_k(gt_size=4, k=50) == 1.0
    for gt in (1, 3, 89, 410, 680):
        for k in (1, 5, 10, 50):
            assert ideal_recall_at_k(gt, k) == recall_ceiling_without_filtering(gt, 0, k)


def test_ideal_recall_reaches_one_when_k_covers_gt():
    assert ideal_recall_at_k(3, 3) == 1.0
    assert ideal_recall_at_k(680, 50) < 0.08


def test_random_floor_is_k_over_n_and_independent_of_gt():
    """E[Recall@K] = k/N for a uniform ranking -- notably independent of |GT|."""
    assert abs(random_recall_at_k(1390, 10) - 10 / 1390) < 1e-12
    assert random_recall_at_k(1390, 0) == 0.0
    assert random_recall_at_k(0, 10) == 0.0
    assert random_recall_at_k(5, 50) == 1.0


def test_recall_efficiency_is_a_ratio_to_the_ideal():
    assert abs(recall_efficiency(0.25, 1.0) - 0.25) < 1e-12
    assert abs(recall_efficiency(0.10, 0.40) - 0.25) < 1e-12
    assert recall_efficiency(0.5, 0.0) == 1.0
    assert recall_efficiency(1.0, 1.0) == 1.0
    assert recall_efficiency(1.5, 1.0) == 1.0
    assert recall_efficiency(-0.1, 1.0) == 0.0


def test_headroom_capture_ignores_the_luck_component():
    ideal, floor = 0.40, 0.01
    assert abs(headroom_capture(0.01, ideal, floor)) < 1e-12
    assert abs(headroom_capture(0.40, ideal, floor) - 1.0) < 1e-12
    assert abs(headroom_capture(0.205, ideal, floor) - 0.5) < 1e-12
    # plain efficiency would say 0.5125 for the same point
    assert abs(recall_efficiency(0.205, ideal) - 0.5125) < 1e-9


def test_headroom_capture_degenerate_spans():
    assert headroom_capture(0.3, 0.3, 0.3) == 1.0
    assert headroom_capture(0.1, 0.3, 0.3) == 0.0


def test_query_score_carries_ideal_floor_and_ratios():
    score = QueryScore.build(
        qid="q", category="attr", ranked_uids=["a", "x", "b"], gt_uids=REL,
        universe_size=100, ks=(1, 4),
    )
    assert score.ceiling[1] == 0.25 and score.ceiling[4] == 1.0
    assert abs(score.floor[1] - 1 / 100) < 1e-12
    assert abs(score.efficiency[1] - 1.0) < 1e-12
    assert abs(score.efficiency[4] - 0.5) < 1e-12
    assert abs(score.headroom[1] - 1.0) < 1e-12
    assert abs(score.headroom[4] - (0.5 - 0.04) / (1.0 - 0.04)) < 1e-12
    assert {"efficiency", "headroom", "floor"} <= set(score.as_dict())


def test_aggregate_exposes_efficiency_columns():
    s1 = QueryScore.build(qid="1", category="c", ranked_uids=["a"], gt_uids=REL, ks=(1,))
    s2 = QueryScore.build(qid="2", category="c", ranked_uids=["x"], gt_uids=REL, ks=(1,))
    agg = aggregate("g", [s1, s2])
    assert abs(agg.efficiency[1] - 0.5) < 1e-12
    row = agg.efficiency_row([1])
    assert {"ideal@1", "R@1", "RER@1", "HC@1"} <= set(row)


def test_efficiency_ratio_reproduces_the_reported_headline():
    """Self-consistency with the published K=10 numbers (ideal 0.3834)."""
    baseline_eff = recall_efficiency(0.0895, 0.3834)
    enhanced_eff = recall_efficiency(0.3835, 0.3834)
    assert 0.23 < baseline_eff < 0.24
    assert abs(enhanced_eff - 1.0) < 1e-3
    assert enhanced_eff / baseline_eff > 4.0


# ---------------------------------------------------------------------------
# per-query record and aggregation
# ---------------------------------------------------------------------------

def test_query_score_matches_the_function_level_results():
    ranked = ["a", "x", "b"]
    score = QueryScore.build(
        qid="q1", category="attr", ranked_uids=ranked, gt_uids=REL,
        selectivity=0.5, universe_size=8, ks=(1, 3),
    )
    assert score.gt_size == 4
    assert score.returned == 3
    assert score.recall == {1: 0.25, 3: 0.5}
    assert abs(score.ndcg[3] - ndcg_at_k(ranked, REL, 3)) < 1e-12
    assert score.mrr == 1.0


def test_query_score_records_the_ceiling_per_k():
    score = QueryScore.build(
        qid="q", category="attr", ranked_uids=[], gt_uids=REL,
        universe_size=100, ks=(1, 10),
    )
    assert abs(score.ceiling[1] - 0.25) < 1e-12
    assert score.ceiling[10] == 1.0


def test_aggregate_averages_each_metric():
    s1 = QueryScore.build(qid="1", category="c", ranked_uids=["a"], gt_uids=REL, ks=(1,))
    s2 = QueryScore.build(qid="2", category="c", ranked_uids=["x"], gt_uids=REL, ks=(1,))
    agg = aggregate("all", [s1, s2])
    assert agg.count == 2
    assert abs(agg.recall[1] - 0.125) < 1e-12        # (0.25 + 0.0) / 2
    assert abs(agg.mrr - 0.5) < 1e-12


def test_aggregate_of_nothing_is_empty_not_an_error():
    agg = aggregate("empty", [])
    assert agg.count == 0
    assert agg.recall == {}


def test_aggregate_row_has_the_reporting_columns():
    score = QueryScore.build(
        qid="q", category="c", ranked_uids=["a"], gt_uids=REL,
        selectivity=0.25, ks=(1, 5),
    )
    row = aggregate("grp", [score]).as_row([1, 5])
    assert row["group"] == "grp" and row["n"] == 1
    assert {"R@1", "R@5", "nDCG@1", "nDCG@5", "MRR", "rho"} <= set(row)
    assert row["rho"] == 0.25


# ---------------------------------------------------------------------------
# a sanity property: perfect answers must score perfectly at every k >= |Rel|
# ---------------------------------------------------------------------------

def test_perfect_and_hopeless_extremes():
    perfect = list(REL)
    hopeless = ["x", "y", "z", "w"]
    for k in (4, 10, 50):
        assert recall_at_k(perfect, REL, k) == 1.0
        assert recall_at_k(hopeless, REL, k) == 0.0
        assert abs(ndcg_at_k(perfect, REL, k) - 1.0) < 1e-12
        assert ndcg_at_k(hopeless, REL, k) == 0.0
    assert mrr(perfect, REL) == 1.0
    assert mrr(hopeless, REL) == 0.0


# ---------------------------------------------------------------------------
# standalone runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  ERROR {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
