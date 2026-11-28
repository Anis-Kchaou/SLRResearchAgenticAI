"""Index hybride : BM25 (lexical) + vecteurs denses (NumPy/FAISS) + métadonnées SQLite."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from ..config import Settings
from ..models import Chunk, Paper
from ..glossary import ALIASES, alias_hit
from ..text import content_terms
from .bm25 import BM25Index
from .embeddings import Embedder, get_embedder
from .store import SQLiteStore
from .vector_store import get_vector_store


@dataclass
class Filters:
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    authors: Optional[list[str]] = None        # sous-chaînes, insensibles à la casse (OU)
    sources: Optional[list[str]] = None
    study_types: Optional[list[str]] = None
    domains: Optional[list[str]] = None
    methods: Optional[list[str]] = None        # mots-clés qui doivent apparaître dans le chunk (OU)
    min_quality: Optional[float] = None
    paper_ids: Optional[list[str]] = None

    def is_empty(self) -> bool:
        return not any(v not in (None, [], "") for v in self.__dict__.values())

    def matches(self, c: Chunk) -> bool:
        if self.year_min is not None and (c.year is None or c.year < self.year_min):
            return False
        if self.year_max is not None and (c.year is None or c.year > self.year_max):
            return False
        if self.authors and not any(a.lower() in " ".join(c.authors).lower() for a in self.authors):
            return False
        if self.sources and c.source.lower() not in [s.lower() for s in self.sources]:
            return False
        if self.study_types and c.study_type.lower() not in [s.lower() for s in self.study_types]:
            return False
        if self.domains and not any(d.lower() in c.domain.lower() for d in self.domains):
            return False
        if self.methods and not any(m.lower() in c.text.lower() or m.lower() in c.title.lower() for m in self.methods):
            return False
        if self.min_quality is not None and (c.quality is None or c.quality < self.min_quality):
            return False
        if self.paper_ids and c.paper_id not in self.paper_ids:
            return False
        return True

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "Filters":
        d = d or {}
        names = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in names})


class HybridIndex:
    def __init__(self, settings: Optional[Settings] = None, store: Optional[SQLiteStore] = None,
                 embedder: Optional[Embedder] = None):
        self.settings = settings or Settings()
        self.store = store or SQLiteStore(self.settings.db_path)
        self.embedder = embedder or get_embedder(self.settings)
        self._reset_memory()
        self._load_from_store()

    def _reset_memory(self) -> None:
        self.bm25 = BM25Index()
        self.vectors = get_vector_store(self.settings.vector_backend, self.embedder.dim)
        self.chunks: dict[str, Chunk] = {}
        self.papers: dict[str, Paper] = {}

    def _load_from_store(self) -> None:
        for p in self.store.all_papers():
            self.papers[p.paper_id] = p
        self._index_chunks(self.store.all_chunks())

    def _index_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        new = [c for c in chunks if c.chunk_id not in self.chunks]
        if not new:
            return []
        vecs = self.embedder.embed([c.index_text() for c in new])
        for c in new:
            self.chunks[c.chunk_id] = c
            self.bm25.add(c.chunk_id, content_terms(c.index_text()))
        self.vectors.add([c.chunk_id for c in new], vecs)
        return new

    # --- écriture
    def add_paper(self, paper: Paper) -> None:
        self.papers[paper.paper_id] = paper
        self.store.upsert_paper(paper)

    def add_chunks(self, chunks: list[Chunk]) -> int:
        new = self._index_chunks(chunks)
        if new:
            self.store.add_chunks(new)
        return len(new)

    def delete_paper(self, paper_id: str) -> None:
        self.store.delete_paper(paper_id)
        self._reset_memory()
        self._load_from_store()

    # --- lecture
    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        return self.chunks.get(chunk_id)

    def chunks_of(self, paper_id: str) -> list[Chunk]:
        return sorted((c for c in self.chunks.values() if c.paper_id == paper_id), key=lambda c: (c.page, c.chunk_id))

    def allowed_ids(self, filters: Optional[Filters]) -> Optional[set[str]]:
        if filters is None or filters.is_empty():
            return None
        return {cid for cid, c in self.chunks.items() if filters.matches(c)}

    def lexical_search(self, query: str, k: int, filters: Optional[Filters] = None) -> list[tuple[str, float]]:
        return self.bm25.search(content_terms(query), k, self.allowed_ids(filters))

    def dense_search(self, query: str, k: int, filters: Optional[Filters] = None) -> list[tuple[str, float]]:
        if not self.chunks:
            return []
        q = self.embedder.embed([query])[0]
        return self.vectors.search(q, k, self.allowed_ids(filters))

    def idf(self, term: str) -> float:
        """IDF d'un terme ; les termes absents du corpus reçoivent l'IDF maximal."""
        if self.bm25.n_docs == 0:
            return 1.0
        n = self.bm25.df.get(term, 0)
        return math.log(1.0 + (self.bm25.n_docs + 0.5) / (n + 0.5))

    def weight(self, term: str) -> float:
        """Poids d'un terme de requête : IDF, ou IDF de son alias s'il est présent dans le corpus."""
        w = self.idf(term)
        for a in ALIASES.get(term, ()):
            if self.has_term(a):
                w = min(w, self.idf(a))
        return w

    def coverage(self, terms: list[str], body: set, head: set | None = None) -> float:
        """Couverture IDF-pondérée des termes : dans le corps = 1, seulement dans le titre = 0.5."""
        if not terms:
            return 0.0
        head = head or set()
        total = sum(self.weight(t) for t in terms)
        hit = sum(self.weight(t) * (1.0 if alias_hit(t, body) else 0.5 if alias_hit(t, head) else 0.0) for t in terms)
        return hit / total if total else 0.0

    def has_term(self, term: str) -> bool:
        return self.bm25.has_term(term)

    def stats(self) -> dict:
        years = [p.year for p in self.papers.values() if p.year]
        return {"papers": len(self.papers), "chunks": len(self.chunks),
                "years": [min(years), max(years)] if years else None,
                "vector_backend": type(self.vectors).__name__, "embedder": type(self.embedder).__name__}
