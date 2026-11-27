import math
from typing import Iterable


def precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = ranked_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / k


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = ranked_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    if not relevant_ids:
        return 0.0
    for idx, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / idx
    return 0.0


def mean_reciprocal_rank(
    rankings: list[list[str]],
    relevant_sets: list[set[str]],
) -> float:
    if not rankings or len(rankings) != len(relevant_sets):
        return 0.0
    scores = [
        reciprocal_rank(ranked, rel)
        for ranked, rel in zip(rankings, relevant_sets)
    ]
    return sum(scores) / len(scores)


def dcg_at_k(
    ranked_ids: list[str],
    relevance_grades: dict[str, int],
    k: int,
) -> float:
    if k <= 0:
        return 0.0
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_ids[:k], start=1):
        rel = relevance_grades.get(doc_id, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(idx + 1)
    return dcg


def ndcg_at_k(
    ranked_ids: list[str],
    relevance_grades: dict[str, int],
    k: int,
) -> float:
    if k <= 0 or not relevance_grades:
        return 0.0
    ideal_grades = sorted(
        (g for g in relevance_grades.values() if g > 0),
        reverse=True,
    )[:k]
    if not ideal_grades:
        return 0.0
    idcg = sum(
        (2**rel - 1) / math.log2(idx + 1)
        for idx, rel in enumerate(ideal_grades, start=1)
    )
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(ranked_ids, relevance_grades, k) / idcg


def evaluate_ranking(
    ranked_ids: list[str],
    relevance_grades: dict[str, int],
    ks: Iterable[int] = (5, 10),
    binary_threshold: int = 2,
) -> dict[str, float]:
    # Grades >= binary_threshold count as relevant for binary metrics (P@K, R@K, MRR).
    # NDCG@K uses full graded relevance labels (0..3).
    relevant_ids = {
        doc_id for doc_id, grade in relevance_grades.items() if grade >= binary_threshold
    }
    metrics: dict[str, float] = {
        "mrr": round(reciprocal_rank(ranked_ids, relevant_ids), 4),
    }
    for k in ks:
        metrics[f"precision@{k}"] = round(precision_at_k(ranked_ids, relevant_ids, k), 4)
        metrics[f"recall@{k}"] = round(recall_at_k(ranked_ids, relevant_ids, k), 4)
        metrics[f"ndcg@{k}"] = round(ndcg_at_k(ranked_ids, relevance_grades, k), 4)
    return metrics
