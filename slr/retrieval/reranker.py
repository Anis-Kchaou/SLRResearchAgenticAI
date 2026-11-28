"""Reranking : réordonne le top-20 pour ne garder que le top-5.

* LexicalCrossReranker : « cross-scorer » sans modèle (couverture pondérée par IDF + bigrammes
  adjacents + terme dans le titre). Repli hors-ligne.
* CrossEncoderReranker : vrai cross-encoder (sentence-transformers, optionnel).
"""
from __future__ import annotations

from typing import Optional, Protocol

from ..glossary import alias_hit, analyze_query
from ..index.hybrid_index import HybridIndex
from ..models import ScoredChunk
from ..text import content_terms


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]: ...


class LexicalCrossReranker:
    def __init__(self, index: HybridIndex):
        self.index = index

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        info = analyze_query(query)
        q_terms = info.terms
        if not q_terms:
            return candidates[:top_k]
        q_bigrams = set(zip(q_terms, q_terms[1:]))
        total_idf = sum(self.index.weight(t) for t in q_terms) or 1.0
        out: list[ScoredChunk] = []
        for sc in candidates:
            seq = content_terms(sc.chunk.index_text())
            terms = set(seq)
            cover = sum(self.index.weight(t) for t in q_terms if alias_hit(t, terms)) / total_idf
            bigrams = set(zip(seq, seq[1:]))
            bi = len(q_bigrams & bigrams) / len(q_bigrams) if q_bigrams else 0.0
            title_terms = set(content_terms(sc.chunk.title))
            tt = sum(t in title_terms for t in q_terms) / len(q_terms)
            score = 0.7 * cover + 0.2 * bi + 0.1 * tt
            comps = dict(sc.components)
            comps["rerank"] = score
            out.append(ScoredChunk(sc.chunk, score, comps))
        out.sort(key=lambda s: (-s.score, s.chunk.chunk_id))
        return out[:top_k]


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder                # dépendance optionnelle

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores = self.model.predict([(query, c.chunk.text) for c in candidates])
        out = []
        for sc, s in zip(candidates, scores):
            comps = dict(sc.components)
            comps["rerank"] = float(s)
            out.append(ScoredChunk(sc.chunk, float(s), comps))
        out.sort(key=lambda s: (-s.score, s.chunk.chunk_id))
        return out[:top_k]


def get_reranker(kind: str, index: HybridIndex, model_name: str = "") -> Reranker:
    if kind == "cross-encoder":
        return CrossEncoderReranker(model_name)
    return LexicalCrossReranker(index)
