"""Métriques d'évaluation : retrieval, génération, abstention, coût."""
from __future__ import annotations

import math

from ..glossary import text_covers_facet


def precision_at_k(ranked: list[tuple[str, int]], relevant: set[tuple[str, int]], k: int) -> float:
    top = ranked[:k]
    return sum(1 for r in top if r in relevant) / k if k else 0.0


def recall_at_k(ranked, relevant, k: int) -> float:
    if not relevant:
        return 0.0
    return len({r for r in ranked[:k] if r in relevant}) / len(relevant)


def mrr(ranked, relevant) -> float:
    for i, r in enumerate(ranked, start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, relevant, k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(ranked[:k], start=1) if r in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def relevant_docs_found(ranked, relevant, k: int) -> float:
    """Taux de documents (papiers) pertinents retrouvés dans le top-k."""
    gold = {p for p, _ in relevant}
    if not gold:
        return 0.0
    return len({p for p, _ in ranked[:k]} & gold) / len(gold)


def facet_coverage(chunks_text: list[str], facets: list[str]) -> float:
    if not facets:
        return 1.0
    return sum(any(text_covers_facet(t, f) for t in chunks_text) for f in facets) / len(facets)


def completeness(answer: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    low = answer.lower()
    return sum(k.lower() in low for k in keywords) / len(keywords)
