"""Fusion de classements : pondération (min-max) et Reciprocal Rank Fusion (RRF)."""
from __future__ import annotations

from collections import defaultdict


def minmax(results: list[tuple[str, float]]) -> dict[str, float]:
    if not results:
        return {}
    scores = [s for _, s in results]
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-12:
        return {i: 1.0 for i, _ in results}
    return {i: (s - lo) / (hi - lo) for i, s in results}


def weighted_fusion(lexical: list[tuple[str, float]], dense: list[tuple[str, float]],
                    w_lex: float = 0.4, w_sem: float = 0.6) -> list[tuple[str, float, dict[str, float]]]:
    """score_final = w_lex * lexical_norm + w_sem * dense_norm  (cf. cahier des charges : 0.4 / 0.6)."""
    lex, den = minmax(lexical), minmax(dense)
    out = []
    for cid in set(lex) | set(den):
        l, d = lex.get(cid, 0.0), den.get(cid, 0.0)
        out.append((cid, w_lex * l + w_sem * d, {"lexical": l, "dense": d}))
    out.sort(key=lambda x: (-x[1], x[0]))
    return out


def rrf(rankings: list[list[str]], k: int = 60, normalize: bool = True) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion : score(d) = Σ 1 / (k + rang_i(d)). Normalisé par le nb de listes."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] += 1.0 / (k + rank)
    n = max(len(rankings), 1) if normalize else 1
    out = [(cid, s / n) for cid, s in scores.items()]
    out.sort(key=lambda x: (-x[1], x[0]))
    return out
