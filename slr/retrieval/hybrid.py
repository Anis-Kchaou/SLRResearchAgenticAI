"""Retriever hybride : lexical / sémantique / pondéré / RRF, multi-requêtes parallèle, filtres, reranking."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from ..config import Settings
from ..glossary import analyze_query
from ..index.hybrid_index import Filters, HybridIndex
from ..models import ScoredChunk
from .fusion import rrf, weighted_fusion
from .reranker import Reranker

RETRIEVAL_MODES = ("lexical", "semantic", "hybrid", "hybrid_rrf")


class HybridRetriever:
    def __init__(self, index: HybridIndex, settings: Optional[Settings] = None, reranker: Optional[Reranker] = None):
        self.index = index
        self.settings = settings or index.settings
        self.reranker = reranker

    def retrieve(self, query: str, k: Optional[int] = None, mode: str = "hybrid",
                 filters: Optional[Filters] = None) -> list[ScoredChunk]:
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"mode de retrieval inconnu : {mode}")
        k = k or self.settings.top_k_retrieve
        q = analyze_query(query).translated or query           # FR -> EN (glossaire)
        pool = max(k, self.settings.top_k_retrieve)
        lex = self.index.lexical_search(q, pool, filters) if mode != "semantic" else []
        den = self.index.dense_search(q, pool, filters) if mode != "lexical" else []
        if mode == "lexical":
            fused = [(i, s, {"lexical": s}) for i, s in lex]
        elif mode == "semantic":
            fused = [(i, s, {"dense": s}) for i, s in den]
        elif mode == "hybrid_rrf":
            fused = [(i, s, {}) for i, s in rrf([[i for i, _ in lex], [i for i, _ in den]], self.settings.rrf_k)]
        else:
            fused = weighted_fusion(lex, den, self.settings.weight_lexical, self.settings.weight_semantic)
        out = []
        for cid, score, comps in fused[:k]:
            chunk = self.index.get_chunk(cid)
            if chunk is not None:
                out.append(ScoredChunk(chunk, float(score), dict(comps)))
        return out

    def multi_retrieve(self, queries: list[str], k: Optional[int] = None, mode: str = "hybrid",
                       filters: Optional[Filters] = None) -> list[ScoredChunk]:
        """Recherche parallèle de plusieurs variantes puis fusion RRF (ordre déterministe)."""
        k = k or self.settings.top_k_retrieve
        if len(queries) == 1:
            return self.retrieve(queries[0], k, mode, filters)
        with ThreadPoolExecutor(max_workers=min(4, len(queries))) as ex:
            results = list(ex.map(lambda q: self.retrieve(q, k, mode, filters), queries))
        fused = rrf([[sc.chunk.chunk_id for sc in r] for r in results], self.settings.rrf_k)
        by_id = {sc.chunk.chunk_id: sc for r in results for sc in reversed(r)}
        out = []
        for cid, score in fused[:k]:
            base = by_id[cid]
            comps = dict(base.components)
            comps["rrf"] = score
            out.append(ScoredChunk(base.chunk, score, comps))
        return out

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: Optional[int] = None) -> list[ScoredChunk]:
        top_k = top_k or self.settings.top_k_final
        if self.reranker is None:
            return candidates[:top_k]
        q = analyze_query(query).translated or query
        return self.reranker.rerank(q, candidates, top_k)
