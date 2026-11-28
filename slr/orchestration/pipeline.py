"""Pipeline agentique : noeuds du diagramme (Planner -> Search -> Screening -> Ingestion -> Retrieval
hybride -> Self-RAG/CRAG -> Extraction -> Synthèse -> Vérificateur -> Rapport) + routage + budget.

Quatre modes comparables (cf. évaluation) :
  fixed          : un seul retrieval sémantique top-k, pas d'analyse, pas de vérification, pas d'abstention
  hybrid         : retrieval hybride pondéré (lexical + dense), sans agent
  agentic        : planner + multi-requêtes + Self-RAG/CRAG (boucle ciblée) + vérificateur + abstention
  agentic_rerank : idem + reranker sur le top-20
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from ..agents.extraction import ExtractionAgent
from ..agents.planner import PlannerAgent, Plan
from ..agents.report import ReportBuilder
from ..agents.screening import Criteria, ScreeningAgent
from ..agents.search import SearchAgent, SearchClient, default_clients
from ..agents.selfrag import SelfRAGGrader
from ..agents.synthesis import LEAD, SynthesisAgent
from ..agents.verifier import EvidenceVerifier
from ..config import MODES, Settings
from ..index.hybrid_index import Filters, HybridIndex
from ..ingestion.pipeline import IngestionPipeline
from ..llm import LLMGateway
from ..models import Answer, abstain_message
from ..retrieval.hybrid import HybridRetriever
from ..retrieval.multiquery import expand_query, targeted_queries
from .budget import Budget, BudgetExceeded
from .graph import END, MiniGraph
from .state import RQWork, SLRState


@dataclass(frozen=True)
class ModeConfig:
    name: str
    retrieval_mode: str
    use_planner: bool
    multiquery: bool
    rerank: bool
    selfrag: bool
    targeted: bool
    verifier: bool
    allow_abstain: bool


MODE_CONFIGS = {
    "fixed": ModeConfig("fixed", "semantic", False, False, False, False, False, False, False),
    "hybrid": ModeConfig("hybrid", "hybrid", False, False, False, False, False, False, False),
    "agentic": ModeConfig("agentic", "hybrid", True, True, False, True, True, True, True),
    "agentic_rerank": ModeConfig("agentic_rerank", "hybrid", True, True, True, True, True, True, True),
}

NODE_LABELS = {
    "planner": "Analyse de la question",
    "search": "Recherche bibliographique",
    "screening": "Sélection des articles",
    "ingestion": "Ingestion des articles retenus",
    "retrieval": "Recherche des passages pertinents",
    "selfrag": "Évaluation de la pertinence des preuves",
    "extraction": "Extraction des preuves",
    "synthesis": "Synthèse de la réponse",
    "verifier": "Vérification des citations",
    "report": "Préparation du rapport final",
}


class SLRPipeline:
    def __init__(self, index: HybridIndex, retriever: HybridRetriever, llm: LLMGateway, settings: Optional[Settings] = None,
                 mode: str = "agentic_rerank", search_clients: Optional[list[SearchClient]] = None,
                 criteria: Optional[Criteria] = None,
                 progress_callback: Optional[Callable[[dict[str, Any]], None]] = None):
        if mode not in MODES:
            raise ValueError(f"mode inconnu : {mode} (attendu : {MODES})")
        self.index, self.retriever, self.llm = index, retriever, llm
        self.settings = settings or index.settings
        self.cfg = MODE_CONFIGS[mode]
        self.budget: Budget = llm.budget
        self.search_clients = search_clients
        self.criteria = criteria
        self.progress_callback = progress_callback
        self.extractor = ExtractionAgent(index, llm)
        self.grader = SelfRAGGrader(index, llm, self.settings)
        self.synth = SynthesisAgent(index, llm)
        self.verifier = EvidenceVerifier(index, self.settings.grounding_threshold)
        self.reporter = ReportBuilder(index, self.extractor)
        self.graph = self._build_graph()

    # ------------------------------------------------------------------ API
    def new_state(self, question: str = "", topic: str = "", filters: Optional[Filters] = None, run_search: bool = False) -> SLRState:
        return SLRState(mode=self.cfg.name, question=question, topic=topic, filters=filters or Filters(),
                        run_search=run_search, progress_callback=self.progress_callback)

    def run(self, state: SLRState) -> SLRState:
        return self.graph.run(state)

    # ---------------------------------------------------------------- graphe
    def _build_graph(self) -> MiniGraph:
        g = MiniGraph()
        names = ["planner", "search", "screening", "ingestion", "retrieval", "selfrag", "extraction",
                 "synthesis", "verifier", "report"]
        for n in names:
            g.add_node(n, self._safe(getattr(self, f"n_{n}"), n))
        g.set_entry("planner")

        def guard(default):
            return lambda s: "report" if (s.budget_exhausted and default != "report") else default

        g.add_conditional_edges("planner", lambda s: "report" if s.budget_exhausted else ("search" if s.run_search else "retrieval"))
        g.add_conditional_edges("search", guard("screening"))
        g.add_conditional_edges("screening", guard("ingestion"))
        g.add_conditional_edges("ingestion", guard("retrieval"))
        g.add_conditional_edges("retrieval", guard("selfrag"))
        g.add_conditional_edges("selfrag", lambda s: "report" if s.budget_exhausted else (
            "retrieval" if any(w.needs_targeted for w in s.work.values()) else "extraction"))
        g.add_conditional_edges("extraction", guard("synthesis"))
        g.add_conditional_edges("synthesis", guard("verifier"))
        g.add_conditional_edges("verifier", guard("report"))
        g.add_edge("report", END)
        return g

    def _safe(self, fn, name):
        def wrapper(state: SLRState) -> SLRState:
            self._emit_progress(name, "started", NODE_LABELS[name])
            try:
                result = fn(state) or state
            except BudgetExceeded as exc:
                state.budget_exhausted = True
                state.log(name, "Budget épuisé", str(exc))
                result = state
            self._emit_progress(name, "completed", NODE_LABELS[name])
            return result
        return wrapper

    def _emit_progress(self, node: str, status: str, message: str, tool: Optional[str] = None) -> None:
        if self.progress_callback is not None:
            event = {"status": status, "node": node, "message": message}
            if tool:
                event["tool"] = tool
            self.progress_callback(event)

    # ---------------------------------------------------------------- noeuds
    def n_planner(self, state: SLRState) -> SLRState:
        text = state.topic or state.question
        if self.cfg.use_planner:
            plan = PlannerAgent(self.llm).plan(text, single_question=not state.topic)
        else:
            plan = Plan.simple(text)
        state.plan, state.language = plan, plan.language
        state.work = {rq.rq_id: RQWork(rq) for rq in plan.rqs}
        state.log("planner", "Question analysée", {"language": plan.language, "pico": plan.pico})
        state.log("planner", "Facettes identifiées", {rq.rq_id: rq.facets for rq in plan.rqs})
        return state

    def n_search(self, state: SLRState) -> SLRState:
        clients = self.search_clients or default_clients(self.settings, self.index)
        agent = SearchAgent(clients, self.budget, progress_callback=self.progress_callback)
        state.candidates = agent.run(state.plan.search_queries)
        state.log("search", "Recherche bibliographique (ReAct)", {"candidates": len(state.candidates), "react_trace": agent.trace})
        return state

    def n_screening(self, state: SLRState) -> SLRState:
        self._emit_progress(
            "screening",
            "tool_started",
            "ScreeningAgent : règles d'inclusion/exclusion, déduplication et évaluation de pertinence.",
            tool="ScreeningAgent",
        )
        agent = ScreeningAgent(self.llm)
        state.included, decisions = agent.screen(state.candidates, state.topic or state.question, self.criteria)
        state.decisions = [d.to_dict() for d in decisions]
        from collections import Counter
        state.log("screening", "Screening (règles + pertinence + dédup)", dict(Counter(d["decision"] for d in state.decisions)))
        self._emit_progress(
            "screening",
            "tool_completed",
            f"ScreeningAgent : {len(state.included)} article(s) retenu(s) sur {len(state.candidates)}.",
            tool="ScreeningAgent",
        )
        return state

    def n_ingestion(self, state: SLRState) -> SLRState:
        self._emit_progress(
            "ingestion",
            "tool_started",
            "IngestionPipeline : enregistrement des métadonnées et passages dans SQLite.",
            tool="IngestionPipeline + SQLiteStore",
        )
        rep = IngestionPipeline(self.index, self.settings).ingest_metadata_only(state.included)
        state.ingest_report = rep.to_dict()
        if state.included:                                   # on restreint le retrieval aux papiers retenus
            state.filters.paper_ids = [p.paper_id for p in state.included]
        state.log("ingestion", "Ingestion des papiers retenus", {
            "included": len(state.included), "added_papers": rep.papers_added,
            "chunks_added": rep.chunks_added, "skipped": len(rep.skipped),
        })
        self._emit_progress(
            "ingestion",
            "tool_completed",
            f"SQLiteStore : {rep.papers_added} nouvel(aux) article(s), {rep.chunks_added} passage(s).",
            tool="IngestionPipeline + SQLiteStore",
        )
        return state

    def n_retrieval(self, state: SLRState) -> SLRState:
        cfg, s = self.cfg, self.settings
        for w in state.work.values():
            first = not w.pool and w.rounds == 0 and not w.needs_targeted
            if not (first or w.needs_targeted):
                continue
            if w.needs_targeted:
                queries = targeted_queries(w.rq.text, w.missing_facets)
                w.rounds += 1
                w.needs_targeted = False
                title = "Recherche ciblée (facettes manquantes)"
            else:
                queries = expand_query(w.rq.text, w.rq.facets, self.llm) if cfg.multiquery else [w.rq.text]
                title = "Première recherche hybride" if cfg.retrieval_mode == "hybrid" else "Recherche sémantique"
            affordable = []
            for q in queries:
                if not self.budget.can_search():
                    break
                self.budget.charge_search()
                affordable.append(q)
            if not affordable:
                raise BudgetExceeded("aucune recherche possible : budget épuisé")
            w.queries = affordable
            retrieval_tools = []
            if cfg.retrieval_mode != "semantic":
                retrieval_tools.append("BM25")
            if cfg.retrieval_mode != "lexical":
                retrieval_tools.append(
                    f"{type(self.index.embedder).__name__} + {type(self.index.vectors).__name__}"
                )
            fusion = "RRF" if cfg.retrieval_mode == "hybrid_rrf" or len(affordable) > 1 else "fusion pondérée"
            retrieval_tool = f"HybridRetriever ({' + '.join(retrieval_tools)}, {fusion})"
            self._emit_progress(
                "retrieval",
                "tool_started",
                f"{retrieval_tool} : {len(affordable)} requête(s), mode {cfg.retrieval_mode}.",
                tool=retrieval_tool,
            )
            if cfg.multiquery:
                found = self.retriever.multi_retrieve(affordable, s.top_k_retrieve, cfg.retrieval_mode, state.filters)
            else:
                found = self.retriever.retrieve(affordable[0], s.top_k_final, cfg.retrieval_mode, state.filters)
            merged = {sc.chunk.chunk_id: sc for sc in w.pool}
            for sc in found:
                if sc.chunk.chunk_id not in merged or sc.score > merged[sc.chunk.chunk_id].score:
                    merged[sc.chunk.chunk_id] = sc
            w.pool = sorted(merged.values(), key=lambda x: (-x.score, x.chunk.chunk_id))
            limit = s.top_k_final + 3 * w.rounds
            if cfg.rerank and self.retriever.reranker is not None:
                reranker_name = type(self.retriever.reranker).__name__
                self._emit_progress(
                    "retrieval",
                    "tool_started",
                    f"Réordonnancement de {len(w.pool)} candidat(s) avec {reranker_name}.",
                    tool=reranker_name,
                )
                w.retrieved = self.retriever.rerank(w.rq.text, w.pool, limit)
                self._emit_progress(
                    "retrieval",
                    "tool_completed",
                    f"{reranker_name} : {len(w.retrieved)} passage(s) conservé(s).",
                    tool=reranker_name,
                )
            else:
                w.retrieved = w.pool[:limit]
            self._emit_progress(
                "retrieval",
                "tool_completed",
                f"{retrieval_tool} : {len(found)} résultat(s) fusionné(s), {len(w.retrieved)} passage(s) retenu(s).",
                tool=retrieval_tool,
            )
            state.log("retrieval", title, {"rq": w.rq.rq_id, "queries": affordable, "pool": len(w.pool),
                                           "top": [(sc.chunk.chunk_id, round(sc.score, 4), {k: round(v, 3) for k, v in sc.components.items()})
                                                   for sc in w.retrieved]})
        return state

    def n_selfrag(self, state: SLRState) -> SLRState:
        cfg, s = self.cfg, self.settings
        for w in state.work.values():
            if w.abstained:
                continue
            if not cfg.selfrag:
                w.relevant, w.status = list(w.retrieved), "correct"
                continue
            res = self.grader.grade(w.rq.text, w.rq.facets, w.retrieved)
            w.grades, w.relevant, w.status, w.missing_facets = res.grades, res.relevant, res.status, res.missing_facets
            retry = (cfg.targeted and w.rounds < s.max_targeted_rounds and self.budget.can_search(2) and self.budget.can_call(4)
                     and (res.status != "correct" or bool(res.missing_facets)))
            state.log("selfrag", "Évaluation Self-RAG/CRAG", {"rq": w.rq.rq_id, "status": res.status,
                      "kept": [sc.chunk.chunk_id for sc in res.relevant], "missing_facets": res.missing_facets,
                      "targeted_retrieval": retry})
            if retry:
                w.needs_targeted = True
            elif not res.relevant and cfg.allow_abstain:
                w.abstained, w.abstain_reason = True, "aucune preuve pertinente"
        return state

    def n_extraction(self, state: SLRState) -> SLRState:
        for w in state.work.values():
            if w.abstained:
                continue
            w.evidence = self.extractor.extract(w.rq.text, w.rq.facets, w.relevant)[:8]
            if not w.evidence and self.cfg.allow_abstain:
                w.abstained, w.abstain_reason = True, "aucune citation exploitable"
            state.log("extraction", "Preuves retenues", {"rq": w.rq.rq_id, "evidence": [(e.chunk_id, e.facet) for e in w.evidence]})
        return state

    def n_synthesis(self, state: SLRState) -> SLRState:
        abstained = 0
        for w in state.work.values():
            if w.abstained:
                w.answer = Answer(w.rq.rq_id, abstain_message(state.language), state.language, abstained=True)
                abstained += 1
                continue
            w.answer = self.synth.synthesize(w.rq.rq_id, w.rq.text, w.evidence, state.language)
            if w.answer.abstained:
                w.abstained, w.abstain_reason = True, "aucune preuve"
                abstained += 1
        state.log("synthesis", "Synthèse produite", {"answers": len(state.work), "abstained": abstained})
        return state

    def n_verifier(self, state: SLRState) -> SLRState:
        if not self.cfg.verifier:
            return state
        for w in state.work.values():
            if w.abstained or not w.answer:
                continue
            self._emit_progress(
                "verifier",
                "tool_started",
                f"EvidenceVerifier : contrôle des citations et de leur ancrage pour {w.rq.rq_id}.",
                tool="EvidenceVerifier",
            )
            res = self.verifier.verify_answer(w.answer)
            w.verification = res.to_dict()
            good = [c for c in res.claims if c.supported]
            w.dropped_claims = len(res.claims) - len(good)
            if w.dropped_claims:
                lines = [LEAD.get(state.language, LEAD["en"])]
                for c in good:
                    cites = " ".join(f"[{lab}, page {p}, chunk {cid}]" for lab, p, cid in c.citations)
                    lines.append(f"- {c.text} {cites}")
                w.answer.text = "\n".join(lines)
            if not good and self.cfg.allow_abstain:
                w.abstained, w.abstain_reason = True, "affirmations non fondées"
                w.answer = Answer(w.rq.rq_id, abstain_message(state.language), state.language, abstained=True)
            state.log("verifier", "Preuves vérifiées", {"rq": w.rq.rq_id, "grounded": round(res.grounded_ratio, 3),
                      "claims_supported": len(good), "claims_total": len(res.claims),
                      "citation_accuracy": round(res.citation_accuracy, 3), "dropped": w.dropped_claims})
            self._emit_progress(
                "verifier",
                "tool_completed",
                f"EvidenceVerifier : {len(good)}/{len(res.claims)} affirmation(s) étayée(s), "
                f"{w.dropped_claims} retirée(s).",
                tool="EvidenceVerifier",
            )
        return state

    def n_report(self, state: SLRState) -> SLRState:
        for w in state.work.values():
            if w.answer is None:                              # ex. budget épuisé avant la synthèse
                w.abstained = True
                w.abstain_reason = w.abstain_reason or "budget épuisé"
                w.answer = Answer(w.rq.rq_id, abstain_message(state.language), state.language, abstained=True)
        state.report = self.reporter.build(state, self.budget.snapshot())
        state.log("report", "Réponse finale", {
            "abstained": state.report.abstained,
            "rqs": len(state.report.rqs),
            "papers": len(state.report.table),
        })
        state.report.trace = state.trace
        return state
