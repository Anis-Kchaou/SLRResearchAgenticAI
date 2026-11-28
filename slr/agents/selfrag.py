"""Self-RAG / CRAG : évalue la pertinence des chunks et décide : correct / ambigu / incorrect.

Grade de pertinence d'un chunk = couverture des termes de la question pondérée par l'IDF.
Les termes absents du corpus (ex. « price », « 2026 ») pèsent fortement : une question hors
corpus obtient donc une faible couverture -> abstention.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..config import Settings
from ..glossary import analyze_query, text_covers_facet
from ..index.hybrid_index import HybridIndex
from ..llm import LLMGateway
from ..models import ScoredChunk
from ..text import content_terms


@dataclass
class GradeResult:
    grades: dict[str, float] = field(default_factory=dict)
    relevant: list[ScoredChunk] = field(default_factory=list)
    status: str = "incorrect"                 # correct | ambiguous | incorrect
    missing_facets: list[str] = field(default_factory=list)


class SelfRAGGrader:
    def __init__(self, index: HybridIndex, llm: LLMGateway, settings: Settings):
        self.index, self.llm, self.settings = index, llm, settings

    def _grading_terms(self, question: str) -> list[str]:
        info = analyze_query(question)
        terms = list(info.terms)
        if info.language == "fr":     # on ignore les mots FR non traduits absents du corpus (bruit linguistique)
            drop = {t for t in info.unmapped if not self.index.has_term(t)}
            terms = [t for t in terms if t not in drop]
        return terms

    def grade_chunk(self, terms: list[str], chunk_text: str, title: str = "") -> float:
        return self.index.coverage(terms, set(content_terms(chunk_text)), set(content_terms(title)))

    def grade(self, question: str, facets: list[str], candidates: list[ScoredChunk]) -> GradeResult:
        terms = self._grading_terms(question)

        def heuristic() -> dict[str, float]:
            return {sc.chunk.chunk_id: self.grade_chunk(terms, f"{sc.chunk.section}. {sc.chunk.text}", sc.chunk.title) for sc in candidates}

        prompt = (f"Question: {question}\nChunks: " + " || ".join(f"{sc.chunk.chunk_id}: {sc.chunk.text[:200]}" for sc in candidates)
                  + "\nDonne un score de pertinence 0..1 par chunk (JSON {chunk_id: score}).")
        raw = self.llm.ask_json("self_rag_grade", "Tu juges la pertinence de passages pour une question.", prompt, heuristic)
        grades = heuristic()                      # base déterministe ; le LLM (si en ligne) peut l'affiner
        if isinstance(raw, dict):
            for cid, v in raw.items():
                if cid in grades and isinstance(v, (int, float)):
                    grades[cid] = 0.5 * grades[cid] + 0.5 * float(v)
        relevant = [sc for sc in candidates if grades.get(sc.chunk.chunk_id, 0.0) >= self.settings.relevance_threshold]
        top = max(grades.values(), default=0.0)
        if relevant and top >= self.settings.strong_relevance:
            status = "correct"
        elif relevant:
            status = "ambiguous"
        else:
            status = "incorrect"
        wanted = [f for f in facets if f != "general"]
        missing = [f for f in wanted if not any(text_covers_facet(sc.chunk.text, f) for sc in relevant)] if relevant else wanted
        return GradeResult(grades, relevant, status, missing)
