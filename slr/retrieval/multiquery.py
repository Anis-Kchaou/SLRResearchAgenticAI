"""Recherche multi-requêtes : reformulations, synonymes, traduction FR->EN, requête ciblée par facette."""
from __future__ import annotations

from typing import Optional

from ..glossary import SYNONYMS, analyze_query, facet_keywords
from ..llm import LLMGateway
from ..text import stem, unique


def expand_query(question: str, facets: Optional[list[str]] = None, llm: Optional[LLMGateway] = None,
                 max_variants: int = 4) -> list[str]:
    info = analyze_query(question)
    base = info.translated or question
    keywords = " ".join(unique(info.terms))
    syn_words: list[str] = []
    for t in info.terms:
        syn = SYNONYMS.get(t)
        if syn:
            syn_words.extend(syn.split())
    variants = [base, keywords, f"{keywords} {' '.join(unique(syn_words))}".strip()]
    if facets:
        extra: list[str] = []
        for f in facets:
            extra.extend(facet_keywords(f)[:3])
        variants.append(f"{keywords} {' '.join(unique(extra))}".strip())

    def fallback() -> list[str]:
        return []

    if llm is not None:
        prompt = (f"Question: {question}\nDonne 2 reformulations de recherche (JSON: liste de chaînes), "
                  "dans la langue du corpus (anglais), avec synonymes techniques.")
        extra_q = llm.ask_json("multiquery", "Tu reformules des requêtes de recherche bibliographique.", prompt, fallback)
        if isinstance(extra_q, list):
            variants.extend(str(x) for x in extra_q if isinstance(x, str))
    out = [v for v in unique(v.strip() for v in variants) if v]
    return out[:max_variants]


def targeted_queries(question: str, missing_facets: list[str], max_variants: int = 2) -> list[str]:
    """Requêtes de rattrapage visant les facettes manquantes (boucle CRAG)."""
    info = analyze_query(question)
    keywords = " ".join(unique(info.terms))
    out = []
    for f in missing_facets:
        out.append(f"{keywords} {' '.join(facet_keywords(f)[:5])}".strip())
    if not out:
        out.append(f"{keywords} {' '.join(unique(SYNONYMS.get(t, '') for t in info.terms)).strip()}".strip())
    return unique(out)[:max_variants]


__all__ = ["expand_query", "targeted_queries", "stem"]
