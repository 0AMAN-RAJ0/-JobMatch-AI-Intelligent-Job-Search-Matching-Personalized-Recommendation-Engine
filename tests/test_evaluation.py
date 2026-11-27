import json
from pathlib import Path

import pytest

from app.evaluation.metrics import (
    dcg_at_k,
    evaluate_ranking,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

EVAL_DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "eval" / "eval_dataset.json"


def test_precision_recall_and_mrr_metrics() -> None:
    ranked = ["J1", "J2", "J3", "J4", "J5"]
    relevant = {"J2", "J4", "J6"}

    assert precision_at_k(ranked, relevant, 5) == pytest.approx(2 / 5)
    assert precision_at_k(ranked, relevant, 2) == pytest.approx(1 / 2)
    assert recall_at_k(ranked, relevant, 5) == pytest.approx(2 / 3)
    assert reciprocal_rank(ranked, relevant) == pytest.approx(0.5)

    mrr = mean_reciprocal_rank(
        rankings=[["J1", "J2"], ["J3", "J4"], ["J9", "J8"]],
        relevant_sets=[{"J1"}, {"J4"}, {"J1"}],
    )
    assert mrr == pytest.approx((1.0 + 0.5 + 0.0) / 3.0)


def test_ndcg_rewards_higher_graded_relevance_at_top() -> None:
    grades = {"J_BEST": 3, "J_MED": 2, "J_LOW": 1}

    ideal_order = ["J_BEST", "J_MED", "J_LOW"]
    inverted_order = ["J_LOW", "J_MED", "J_BEST"]

    assert ndcg_at_k(ideal_order, grades, 3) == pytest.approx(1.0)
    assert dcg_at_k(ideal_order, grades, 3) > dcg_at_k(inverted_order, grades, 3)
    assert ndcg_at_k(inverted_order, grades, 3) < 1.0


def test_metrics_handle_empty_and_zero_edge_cases() -> None:
    assert precision_at_k([], {"J1"}, 5) == 0.0
    assert recall_at_k(["J1"], set(), 5) == 0.0
    assert reciprocal_rank(["J1"], {"J9"}) == 0.0
    assert ndcg_at_k(["J1"], {}, 5) == 0.0
    assert ndcg_at_k(["J1"], {"J1": 3}, 0) == 0.0

    summary = evaluate_ranking(["J1", "J2"], {"J1": 3, "J2": 1}, ks=(2,), binary_threshold=2)
    assert summary["mrr"] == 1.0
    assert summary["precision@2"] == 0.5
    assert summary["recall@2"] == 1.0
    assert summary["ndcg@2"] == 1.0


def test_documented_eval_dataset_integrity() -> None:
    assert EVAL_DATASET_PATH.exists(), "Run scripts/build_eval_dataset.py to create eval_dataset.json"
    data = json.loads(EVAL_DATASET_PATH.read_text(encoding="utf-8"))
    assert data["metadata"]["num_cases"] == 20
    assert len(data["cases"]) == 20

    threshold = data["metadata"]["binary_relevance_threshold"]
    for case in data["cases"]:
        grades = case["relevance_grades"]
        assert len(grades) > 0
        assert all(g in {1, 2, 3} for g in grades.values())
        assert any(g >= threshold for g in grades.values()), f"{case['case_id']} lacks grade>={threshold} jobs"
