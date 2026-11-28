"""Embeddings.

* HashingEmbedder : encodeur déterministe sans modèle (hashing trick sur unigrammes + bigrammes
  + trigrammes de caractères). Sert de repli hors-ligne / tests reproductibles. Ce n'est PAS un
  vrai encodeur sémantique.
* SentenceTransformerEmbedder : vrai encodeur dense (optionnel). Pour FR/EN, utiliser un modèle
  multilingue (ex. paraphrase-multilingual-MiniLM-L12-v2).
"""
from __future__ import annotations

import math
import zlib
from collections import defaultdict
from typing import Protocol

import numpy as np

from ..config import Settings
from ..text import content_terms


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _features(self, text: str) -> dict[str, float]:
        terms = content_terms(text)
        feats: dict[str, float] = defaultdict(float)
        for t in terms:
            feats["u:" + t] += 1.0
            if len(t) >= 5:
                padded = f"#{t}#"
                for i in range(len(padded) - 2):
                    feats["c:" + padded[i:i + 3]] += 0.15
        for a, b in zip(terms, terms[1:]):
            feats[f"b:{a}_{b}"] += 0.6
        return feats

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for key, w in self._features(text).items():
                h = zlib.crc32(key.encode("utf-8"))
                sign = 1.0 if (h >> 16) & 1 else -1.0
                out[row, h % self.dim] += sign * math.log1p(w)
            n = np.linalg.norm(out[row])
            if n > 0:
                out[row] /= n
        return out


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer       # dépendance optionnelle

        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def get_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "sentence-transformers":
        return SentenceTransformerEmbedder(settings.embedding_model)
    return HashingEmbedder()
