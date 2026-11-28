"""État partagé de l'orchestrateur (équivalent du « state » LangGraph)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..index.hybrid_index import Filters
from ..models import Answer, Evidence, Paper, ResearchQuestion, ScoredChunk

FACET_LABELS = {
    "method": "méthodes",
    "dataset": "jeux de données",
    "metric": "métriques",
    "result": "résultats",
    "comparison": "comparaison",
    "limitation": "limites",
    "cost": "coûts",
    "robustness": "robustesse",
    "general": "question générale",
}


def _facet_names(values: list[str]) -> str:
    return ", ".join(FACET_LABELS.get(value, value.replace("_", " ")) for value in values)


def _progress_message(node: str, title: str, detail: Any) -> str:
    if node == "planner" and title == "Question analysée" and isinstance(detail, dict):
        pico = detail.get("pico", {})
        values = []
        if isinstance(pico, dict):
            for key, label in (
                ("population", "P"),
                ("intervention", "I"),
                ("comparison", "C"),
                ("outcome", "O"),
            ):
                if pico.get(key):
                    values.append(f"{label}={pico[key]}")
        language = detail.get("language", "inconnue")
        return f"Plan structuré — langue : {language}" + (f" ; PICO : {' | '.join(values)}." if values else ".")
    if node == "planner" and title == "Facettes identifiées" and isinstance(detail, dict):
        groups = []
        for rq_id, facets in detail.items():
            names = _facet_names(facets) if isinstance(facets, list) and facets else "question générale"
            groups.append(f"{rq_id} : {names}")
        return f"Facettes identifiées — {'; '.join(groups)}"
    if node == "search" and isinstance(detail, dict):
        return f"Articles candidats trouvés : {detail.get('candidates', 0)}."
    if node == "screening" and isinstance(detail, dict):
        return (f"Sélection des articles — {detail.get('include', 0)} inclus, "
                f"{detail.get('exclude', 0)} exclus, {detail.get('duplicate', 0)} doublons.")
    if node == "ingestion" and isinstance(detail, dict):
        return (f"Ingestion — {detail.get('included', 0)} retenus, "
                f"{detail.get('added_papers', 0)} nouveaux articles, "
                f"{detail.get('chunks_added', 0)} passages ajoutés.")
    if node == "retrieval" and isinstance(detail, dict):
        retrieved = len(detail.get("top", []))
        queries = detail.get("queries", [])
        query_preview = " | ".join(
            query if len(query) <= 90 else query[:87] + "..."
            for query in queries[:2]
        )
        suffix = f" Requêtes : {query_preview}." if query_preview else ""
        if len(queries) > 2:
            suffix = f" ({len(queries)} requêtes ; premières : {query_preview})."
        return (f"{detail.get('rq', 'Question')} — {detail.get('pool', 0)} candidats, "
                f"{retrieved} passages retenus.{suffix}")
    if node == "selfrag" and isinstance(detail, dict):
        status = {"correct": "suffisante", "ambiguous": "partielle", "incorrect": "insuffisante"}
        message = (f"{detail.get('rq', 'Question')} — pertinence {status.get(detail.get('status'), detail.get('status'))}, "
                   f"{len(detail.get('kept', []))} passages conservés")
        missing = detail.get("missing_facets", [])
        if missing:
            message += f", facettes manquantes : {_facet_names(missing)}"
        if detail.get("targeted_retrieval"):
            message += ", recherche ciblée prévue"
        return message + "."
    if node == "extraction" and isinstance(detail, dict):
        evidence = detail.get("evidence", [])
        facets = sorted({item[1] for item in evidence if len(item) > 1 and item[1] != "general"})
        suffix = f" — facettes : {_facet_names(facets)}" if facets else ""
        return f"{detail.get('rq', 'Question')} — {len(evidence)} preuves extraites{suffix}."
    if node == "synthesis" and isinstance(detail, dict):
        return (f"Synthèse — {detail.get('answers', 0)} réponse(s) produite(s), "
                f"{detail.get('abstained', 0)} abstention(s).")
    if node == "verifier" and isinstance(detail, dict):
        return (f"{detail.get('rq', 'Question')} — {detail.get('claims_supported', 0)}/"
                f"{detail.get('claims_total', 0)} affirmations étayées, "
                f"{detail.get('dropped', 0)} retirée(s).")
    if node == "report" and isinstance(detail, dict):
        abstained = "oui" if detail.get("abstained") else "non"
        return (f"Rapport prêt — {detail.get('rqs', 0)} question(s), "
                f"{detail.get('papers', 0)} article(s) comparé(s), abstention : {abstained}.")
    return title


@dataclass
class RQWork:
    rq: ResearchQuestion
    queries: list[str] = field(default_factory=list)
    pool: list[ScoredChunk] = field(default_factory=list)
    retrieved: list[ScoredChunk] = field(default_factory=list)
    grades: dict[str, float] = field(default_factory=dict)
    relevant: list[ScoredChunk] = field(default_factory=list)
    status: str = "pending"                      # pending | correct | ambiguous | incorrect
    missing_facets: list[str] = field(default_factory=list)
    needs_targeted: bool = False
    rounds: int = 0
    evidence: list[Evidence] = field(default_factory=list)
    answer: Optional[Answer] = None
    verification: Optional[dict] = None
    dropped_claims: int = 0
    abstained: bool = False
    abstain_reason: str = ""


@dataclass
class SLRState:
    mode: str
    question: str = ""
    topic: str = ""
    language: str = "en"
    filters: Filters = field(default_factory=Filters)
    run_search: bool = False
    plan: Any = None
    work: dict[str, RQWork] = field(default_factory=dict)
    candidates: list[Paper] = field(default_factory=list)
    included: list[Paper] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    ingest_report: dict = field(default_factory=dict)
    budget_exhausted: bool = False
    trace: list[dict] = field(default_factory=list)
    report: Any = None
    progress_callback: Optional[Callable[[dict[str, Any]], None]] = field(default=None, repr=False, compare=False)

    def log(self, node: str, title: str, detail: Any = None) -> None:
        event = {"step": len(self.trace) + 1, "node": node, "title": title, "detail": detail}
        self.trace.append(event)
        if self.progress_callback is not None:
            self.progress_callback({
                "status": "progress",
                "step": event["step"],
                "node": node,
                "message": _progress_message(node, title, detail),
            })
