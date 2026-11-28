"""Agent de screening : règles d'inclusion/exclusion + jugement de pertinence + dédoublonnage."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Optional

from ..glossary import alias_hit, analyze_query
from ..llm import LLMGateway
from ..models import Paper
from ..text import content_terms, fold


@dataclass
class Criteria:
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    require_abstract: bool = False
    include_keywords: list[str] = field(default_factory=list)       # au moins un
    exclude_keywords: list[str] = field(default_factory=list)       # aucun
    study_types: list[str] = field(default_factory=list)
    min_relevance: float = 0.3


@dataclass
class Decision:
    paper_id: str
    decision: str            # include | exclude | duplicate
    reason: str = ""
    stage: str = "rules"     # rules | relevance | dedup

    def to_dict(self) -> dict:
        return {"paper_id": self.paper_id, "decision": self.decision, "reason": self.reason, "stage": self.stage}


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", fold(t)).strip()


class ScreeningAgent:
    def __init__(self, llm: LLMGateway):
        self.llm = llm

    def screen(self, papers: list[Paper], topic: str, criteria: Optional[Criteria] = None) -> tuple[list[Paper], list[Decision]]:
        c = criteria or Criteria()
        decisions: list[Decision] = []
        kept: list[Paper] = []
        seen_doi: dict[str, str] = {}
        seen_titles: list[tuple[str, str]] = []
        topic_terms = set(analyze_query(topic).terms)

        for p in papers:
            # 1) règles
            reason = None
            if c.year_min and p.year and p.year < c.year_min:
                reason = f"année {p.year} < {c.year_min}"
            elif c.year_max and p.year and p.year > c.year_max:
                reason = f"année {p.year} > {c.year_max}"
            elif c.require_abstract and not p.abstract.strip():
                reason = "pas de résumé"
            elif c.study_types and p.study_type and p.study_type.lower() not in [s.lower() for s in c.study_types]:
                reason = f"type d'étude « {p.study_type} » non retenu"
            else:
                blob = fold(p.title + " " + p.abstract)
                if any(fold(k) in blob for k in c.exclude_keywords):
                    reason = "mot-clé d'exclusion"
                elif c.include_keywords and not any(fold(k) in blob for k in c.include_keywords):
                    reason = "aucun mot-clé d'inclusion"
            if reason:
                decisions.append(Decision(p.paper_id, "exclude", reason, "rules"))
                continue
            # 2) dédoublonnage (DOI exact, puis titre quasi identique)
            if p.doi and p.doi.lower() in seen_doi:
                decisions.append(Decision(p.paper_id, "duplicate", f"DOI déjà vu ({seen_doi[p.doi.lower()]})", "dedup"))
                continue
            nt = _norm_title(p.title)
            dup = next((pid for pid, t in seen_titles if SequenceMatcher(None, nt, t).ratio() >= 0.92), None)
            if dup:
                decisions.append(Decision(p.paper_id, "duplicate", f"titre quasi identique à {dup}", "dedup"))
                continue
            # 3) pertinence (LLM si en ligne, sinon couverture lexicale du sujet)
            terms = set(content_terms(p.title + " " + p.abstract))
            heur = sum(alias_hit(t, terms) for t in topic_terms) / len(topic_terms) if topic_terms else 1.0
            prompt = f"Sujet: {topic}\nTitre: {p.title}\nRésumé: {p.abstract[:500]}\nPertinent ? (JSON {{'score':0..1}})"
            raw = self.llm.ask_json("screening", "Tu screenes des articles pour une revue systématique.", prompt,
                                    lambda h=heur: {"score": h})
            score = float(raw.get("score", heur)) if isinstance(raw, dict) else heur
            if score < c.min_relevance:
                decisions.append(Decision(p.paper_id, "exclude", f"pertinence {score:.2f} < {c.min_relevance}", "relevance"))
                continue
            decisions.append(Decision(p.paper_id, "include", f"pertinence {score:.2f}", "relevance"))
            kept.append(p)
            if p.doi:
                seen_doi[p.doi.lower()] = p.paper_id
            seen_titles.append((p.paper_id, nt))
        return kept, decisions
