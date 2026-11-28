"""BM25 Okapi avec index inversé incrémental (implémentation maison, sans dépendance)."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Iterable, Optional


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids: list[str] = []
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.df: Counter[str] = Counter()
        self._total_len = 0

    @property
    def n_docs(self) -> int:
        return len(self.ids)

    @property
    def avgdl(self) -> float:
        return self._total_len / self.n_docs if self.n_docs else 0.0

    def add(self, doc_id: str, tokens: list[str]) -> None:
        idx = len(self.ids)
        self.ids.append(doc_id)
        self.doc_len.append(len(tokens))
        self._total_len += len(tokens)
        for term, tf in Counter(tokens).items():
            self.postings[term].append((idx, tf))
            self.df[term] += 1

    def idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1.0 + (self.n_docs - n + 0.5) / (n + 0.5))

    def has_term(self, term: str) -> bool:
        return self.df.get(term, 0) > 0

    def search(self, query_tokens: Iterable[str], k: int = 20, allowed: Optional[set[str]] = None) -> list[tuple[str, float]]:
        scores: dict[int, float] = defaultdict(float)
        avgdl = self.avgdl or 1.0
        for term in set(query_tokens):
            if term not in self.postings:
                continue
            idf = self.idf(term)
            for idx, tf in self.postings[term]:
                dl = self.doc_len[idx]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / avgdl)
                scores[idx] += idf * tf * (self.k1 + 1) / denom
        ranked = sorted(((self.ids[i], s) for i, s in scores.items() if s > 0), key=lambda x: (-x[1], x[0]))
        if allowed is not None:
            ranked = [r for r in ranked if r[0] in allowed]
        return ranked[:k]
