"""Agent Planner : sujet -> questions de recherche (RQ), PICO, facettes et requêtes de recherche."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from pydantic import ValidationError

from ..glossary import analyze_query, detect_facets
from ..llm import LLMGateway
from ..models import ResearchQuestion
from ..text import detect_language, unique

_TEMPLATES = {
    "en": [
        ("What methods are used for {t}?", ["method"]),
        ("Which datasets and metrics are used for {t}?", ["dataset", "metric"]),
        ("What results are reported for {t}?", ["result", "comparison"]),
        ("What limitations and costs are reported for {t}?", ["limitation", "cost"]),
    ],
    "fr": [
        ("Quelles méthodes sont utilisées pour {t} ?", ["method"]),
        ("Quels jeux de données et métriques sont utilisés pour {t} ?", ["dataset", "metric"]),
        ("Quels résultats sont rapportés pour {t} ?", ["result", "comparison"]),
        ("Quelles limites et quels coûts sont rapportés pour {t} ?", ["limitation", "cost"]),
    ],
}


@dataclass
class Plan:
    topic: str
    language: str
    rqs: list[ResearchQuestion]
    pico: dict[str, str] = field(default_factory=dict)
    search_queries: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"topic": self.topic, "language": self.language, "rqs": [r.to_dict() for r in self.rqs],
                "pico": self.pico, "search_queries": self.search_queries}

    @classmethod
    def simple(cls, question: str) -> "Plan":
        """Plan minimal sans analyse (modes RAG fixe / hybride)."""
        return cls(question, detect_language(question),
                   [ResearchQuestion(rq_id="RQ.1", text=question)], {}, [question])


def _pico(topic: str) -> dict[str, str]:
    m = re.split(r"\s+(?:vs\.?|versus|compared (?:to|with)|contre|par rapport (?:à|a))\s+", topic, maxsplit=1, flags=re.I)
    pico = {"population": topic, "intervention": m[0].strip(), "comparison": m[1].strip() if len(m) > 1 else "",
            "outcome": ""}
    outcomes = [f for f in detect_facets(topic) if f in ("result", "cost", "robustness", "metric")]
    pico["outcome"] = ", ".join(outcomes)
    return pico


class PlannerAgent:
    def __init__(self, llm: LLMGateway):
        self.llm = llm

    def plan(self, text: str, single_question: bool) -> Plan:
        language = detect_language(text)
        info = analyze_query(text)
        if single_question:
            facets = detect_facets(text) or ["general"]
            fallback = lambda: {"rqs": [{"text": text, "facets": facets}]}          # noqa: E731
            prompt = f"Analyse cette question de revue de littérature et liste ses facettes : {text}"
        else:
            topic_en = info.translated or text
            fallback = lambda: {"rqs": [{"text": tpl.format(t=text), "facets": f}                  # noqa: E731
                                        for tpl, f in _TEMPLATES[language]]}
            prompt = f"Sujet : {text}\nGénère des questions de recherche (RQ) et leurs facettes (JSON)."
        data = self.llm.ask_json("planner", "Tu planifies une revue systématique (RQ + PICO).", prompt, fallback)
        rqs: list[ResearchQuestion] = []
        try:
            for i, item in enumerate(data["rqs"], start=1):
                if not isinstance(item, dict):
                    raise TypeError("Chaque RQ doit être un objet JSON")
                rq_data = {**item, "rq_id": f"RQ.{i}"}
                if not rq_data.get("facets"):
                    rq_data["facets"] = ["general"]
                rqs.append(ResearchQuestion.model_validate(rq_data))
        except (KeyError, TypeError, AttributeError, ValidationError):
            rqs = []
        if not rqs:
            rqs = [ResearchQuestion(
                rq_id="RQ.1",
                text=text,
                facets=detect_facets(text) or ["general"],
            )]
        queries = unique([info.translated or text, " ".join(info.terms)])
        return Plan(text, language, rqs, _pico(text), [q for q in queries if q])
