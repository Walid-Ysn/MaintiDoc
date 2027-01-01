from __future__ import annotations

import math
from collections.abc import Sequence


def ndcg_at_k(relevances: Sequence[float], k: int) -> float:
    if k < 1:
        raise ValueError("k doit être supérieur ou égal à 1.")
    if any(relevance < 0 for relevance in relevances):
        raise ValueError("Les niveaux de pertinence doivent être positifs ou nuls.")
    ranked = list(relevances[:k])
    ideal = sorted(relevances, reverse=True)[:k]

    def dcg(values: Sequence[float]) -> float:
        return sum((2**value - 1) / math.log2(index + 2) for index, value in enumerate(values))

    ideal_dcg = dcg(ideal)
    return dcg(ranked) / ideal_dcg if ideal_dcg else 0.0


def mrr_at_k(relevances: Sequence[float], k: int) -> float:
    if k < 1:
        raise ValueError("k doit être supérieur ou égal à 1.")
    for index, relevance in enumerate(relevances[:k], start=1):
        if relevance > 0:
            return 1.0 / index
    return 0.0


def mean_ranking_metrics(rankings: Sequence[Sequence[float]]) -> dict[str, float]:
    if not rankings:
        raise ValueError("Le jeu d'évaluation ne contient aucune requête.")
    return {
        "nDCG@5": sum(ndcg_at_k(ranking, 5) for ranking in rankings) / len(rankings),
        "MRR@10": sum(mrr_at_k(ranking, 10) for ranking in rankings) / len(rankings),
    }