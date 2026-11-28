"""Magasins de vecteurs : NumPy (exact, sans dépendance) ou FAISS (optionnel, IndexFlatIP)."""
from __future__ import annotations

from typing import Optional

import numpy as np


class NumpyVectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.ids: list[str] = []
        self._blocks: list[np.ndarray] = []
        self._mat: Optional[np.ndarray] = None

    def add(self, ids: list[str], vecs: np.ndarray) -> None:
        if len(ids):
            self.ids.extend(ids)
            self._blocks.append(np.asarray(vecs, dtype=np.float32))
            self._mat = None

    def _matrix(self) -> np.ndarray:
        if self._mat is None:
            self._mat = np.vstack(self._blocks) if self._blocks else np.zeros((0, self.dim), np.float32)
            self._blocks = [self._mat]
        return self._mat

    def search(self, qvec: np.ndarray, k: int = 20, allowed: Optional[set[str]] = None) -> list[tuple[str, float]]:
        mat = self._matrix()
        if mat.shape[0] == 0:
            return []
        scores = mat @ np.asarray(qvec, dtype=np.float32).reshape(-1)
        order = np.argsort(-scores, kind="stable")
        out: list[tuple[str, float]] = []
        for i in order:
            if allowed is not None and self.ids[i] not in allowed:
                continue
            if scores[i] <= 0:
                break
            out.append((self.ids[i], float(scores[i])))
            if len(out) >= k:
                break
        return out

    def __len__(self) -> int:
        return len(self.ids)


class FaissVectorStore:
    def __init__(self, dim: int):
        import faiss                                                    # dépendance optionnelle

        self.faiss = faiss
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.ids: list[str] = []

    def add(self, ids: list[str], vecs: np.ndarray) -> None:
        if len(ids):
            self.index.add(np.ascontiguousarray(vecs, dtype=np.float32))
            self.ids.extend(ids)

    def search(self, qvec: np.ndarray, k: int = 20, allowed: Optional[set[str]] = None) -> list[tuple[str, float]]:
        n = len(self.ids)
        if n == 0:
            return []
        kk = n if allowed is not None else min(k, n)
        scores, idx = self.index.search(np.ascontiguousarray(qvec.reshape(1, -1), dtype=np.float32), kk)
        out = []
        for s, i in zip(scores[0], idx[0]):
            if i < 0 or s <= 0 or (allowed is not None and self.ids[i] not in allowed):
                continue
            out.append((self.ids[i], float(s)))
            if len(out) >= k:
                break
        return out

    def __len__(self) -> int:
        return len(self.ids)


def get_vector_store(backend: str, dim: int):
    if backend in ("faiss", "auto"):
        try:
            return FaissVectorStore(dim)
        except ImportError:
            if backend == "faiss":
                raise
    return NumpyVectorStore(dim)
