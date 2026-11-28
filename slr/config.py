"""Configuration centrale. Toutes les valeurs peuvent être surchargées par variables d'environnement."""
from __future__ import annotations

import os
from dataclasses import dataclass, replace

from dotenv import load_dotenv

MODES = ("fixed", "hybrid", "agentic", "agentic_rerank")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass
class Settings:
    # Stockage / index
    db_path: str = "data/slr.db"
    embedder: str = "hashing"                    # hashing | sentence-transformers
    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    vector_backend: str = "auto"                 # auto | numpy | faiss
    reranker: str = "lexical"                    # lexical | cross-encoder
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # LLM
    llm_provider: str = "ollama"                 # ollama | offline | anthropic | openai
    llm_model: str = "llama3.1:8b"
    llm_timeout_s: float = 120.0
    ollama_base_url: str = "http://localhost:11434"
    # Retrieval
    weight_lexical: float = 0.4
    weight_semantic: float = 0.6
    top_k_retrieve: int = 20
    top_k_final: int = 5
    rrf_k: int = 60
    # Chunking
    chunk_words: int = 160
    chunk_overlap: int = 30
    # Sécurité / robustesse
    max_pdf_mb: float = 25.0
    max_pages: int = 400
    http_timeout_s: float = 15.0
    http_max_bytes: int = 25 * 1024 * 1024
    # Agentic
    relevance_threshold: float = 0.45
    strong_relevance: float = 0.7
    max_targeted_rounds: int = 1
    grounding_threshold: float = 0.6
    # Budget par question
    max_llm_calls: int = 40
    max_searches: int = 16
    max_tokens: int = 80000
    # Recherche bibliographique en ligne (désactivée par défaut)
    enable_online_search: bool = False
    contact_email: str = ""                      # recommandé pour le "polite pool" OpenAlex/Crossref

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(override=False)
        s = cls()
        s.db_path = _env("SLR_DB_PATH", s.db_path)
        s.embedder = _env("SLR_EMBEDDER", s.embedder)
        s.embedding_model = _env("SLR_EMBEDDING_MODEL", s.embedding_model)
        s.vector_backend = _env("SLR_VECTOR_BACKEND", s.vector_backend)
        s.reranker = _env("SLR_RERANKER", s.reranker)
        s.llm_provider = _env("SLR_LLM_PROVIDER", s.llm_provider)
        s.llm_model = _env("SLR_LLM_MODEL", s.llm_model)
        s.llm_timeout_s = float(_env("SLR_LLM_TIMEOUT_S", str(s.llm_timeout_s)))
        s.ollama_base_url = _env("SLR_OLLAMA_BASE_URL", s.ollama_base_url)
        s.enable_online_search = _env("SLR_ONLINE_SEARCH", "0") in ("1", "true", "yes")
        s.contact_email = _env("SLR_CONTACT_EMAIL", s.contact_email)
        s.max_llm_calls = int(_env("SLR_MAX_LLM_CALLS", str(s.max_llm_calls)))
        s.max_searches = int(_env("SLR_MAX_SEARCHES", str(s.max_searches)))
        return s

    def with_(self, **kw) -> "Settings":
        return replace(self, **kw)
