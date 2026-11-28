"""Service d'orchestration RAG : façade unique utilisée par l'API FastAPI, le CLI et l'UI Streamlit.
Toutes les méthodes publiques renvoient des dict JSON-sérialisables."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from .agents.extraction import ExtractionAgent
from .agents.screening import Criteria
from .agents.search import SearchClient
from .config import MODES, Settings
from .index.hybrid_index import Filters, HybridIndex
from .ingestion.pipeline import IngestionPipeline
from .llm import LLMGateway, make_gateway
from .orchestration.budget import Budget
from .orchestration.pipeline import SLRPipeline
from .retrieval.hybrid import HybridRetriever
from .retrieval.reranker import get_reranker


class SLRService:
    def __init__(self, settings: Optional[Settings] = None, search_clients: Optional[list[SearchClient]] = None):
        self.settings = settings or Settings.from_env()
        self.index = HybridIndex(self.settings)
        self.reranker = get_reranker(self.settings.reranker, self.index, self.settings.reranker_model)
        self.retriever = HybridRetriever(self.index, self.settings, self.reranker)
        self.ingestion = IngestionPipeline(self.index, self.settings)
        self.search_clients = search_clients

    @classmethod
    def in_memory(cls, **overrides) -> "SLRService":
        return cls(Settings(db_path=":memory:", **overrides))

    # ------------------------------------------------------------- ingestion
    def ingest_paths(self, paths: list[str], bib: Optional[str] = None, csv_path: Optional[str] = None) -> dict:
        return self.ingestion.ingest_many(paths, bib, csv_path).to_dict()

    def ingest_directory(self, directory: str, bib: Optional[str] = None, csv_path: Optional[str] = None) -> dict:
        return self.ingestion.ingest_directory(directory, bib, csv_path).to_dict()

    def ingest_ref(self, ref: str) -> dict:
        return self.ingestion.ingest_doi_or_url(ref).to_dict()

    # ---------------------------------------------------------------- pipeline
    def gateway(self, max_llm_calls: Optional[int] = None, max_searches: Optional[int] = None,
                progress_callback: Optional[Callable[[dict[str, Any]], None]] = None) -> LLMGateway:
        s = self.settings
        return make_gateway(
            s,
            Budget(max_llm_calls or s.max_llm_calls, max_searches or s.max_searches, s.max_tokens),
            progress_callback,
        )

    def pipeline(self, mode: str, gateway: Optional[LLMGateway] = None, criteria: Optional[Criteria] = None,
                 progress_callback: Optional[Callable[[dict[str, Any]], None]] = None) -> SLRPipeline:
        if mode not in MODES:
            raise ValueError(f"mode inconnu : {mode} (attendu : {', '.join(MODES)})")
        return SLRPipeline(self.index, self.retriever, gateway or self.gateway(progress_callback=progress_callback),
                           self.settings, mode,
                           self.search_clients, criteria, progress_callback)

    def ask(self, question: str, mode: str = "agentic_rerank", filters: Optional[dict] = None,
            max_llm_calls: Optional[int] = None, max_searches: Optional[int] = None, log: bool = True,
            progress_callback: Optional[Callable[[dict[str, Any]], None]] = None) -> dict:
        import time
        t0 = time.perf_counter()
        pipe = self.pipeline(
            mode,
            self.gateway(max_llm_calls, max_searches, progress_callback),
            progress_callback=progress_callback,
        )
        state = pipe.run(pipe.new_state(question=question, filters=Filters.from_dict(filters)))
        out = state.report.to_dict()
        out.update({"question": question, "latency_s": round(time.perf_counter() - t0, 4)})
        if pipe.llm.errors:
            out["warnings"] = [f"Échec du fournisseur LLM, fallback utilisé : {error}" for error in pipe.llm.errors]
        if log:
            out["run_id"] = self.index.store.log_run(mode, question, out["abstained"], out["markdown"],
                                                     {"budget": out["budget"], "latency_s": out["latency_s"]})
        return out

    def review(self, topic: str, mode: str = "agentic_rerank", criteria: Optional[dict] = None,
               filters: Optional[dict] = None,
               progress_callback: Optional[Callable[[dict[str, Any]], None]] = None) -> dict:
        crit = Criteria(**criteria) if criteria else None
        pipe = self.pipeline(mode, criteria=crit, progress_callback=progress_callback)
        state = pipe.run(pipe.new_state(topic=topic, filters=Filters.from_dict(filters), run_search=True))
        self.index.store.save_screening(state.decisions)
        out = state.report.to_dict()
        out["topic"] = topic
        if pipe.llm.errors:
            out["warnings"] = [f"Échec du fournisseur LLM, fallback utilisé : {error}" for error in pipe.llm.errors]
        out["run_id"] = self.index.store.log_run(mode, topic, out["abstained"], out["markdown"], {"budget": out["budget"]})
        return out

    # -------------------------------------------------------------- consultation
    def stats(self) -> dict:
        runs = self.index.store.list_runs(200)
        calls = [r["metrics"].get("budget", {}).get("llm_calls", 0) for r in runs]
        lat = [r["metrics"].get("latency_s", 0.0) for r in runs]
        return {**self.index.stats(), "questions_processed": len(runs),
                "abstention_rate": round(sum(r["abstained"] for r in runs) / len(runs), 3) if runs else None,
                "avg_llm_calls": round(sum(calls) / len(calls), 2) if calls else None,
                "avg_latency_s": round(sum(lat) / len(lat), 4) if lat else None,
                "llm_provider": self.settings.llm_provider}

    def papers(self) -> list[dict]:
        out = []
        for p in sorted(self.index.papers.values(), key=lambda p: p.paper_id):
            d = p.to_dict()
            d["n_chunks"] = len(self.index.chunks_of(p.paper_id))
            out.append(d)
        return out

    def paper_detail(self, paper_id: str) -> Optional[dict]:
        p = self.index.papers.get(paper_id)
        if p is None:
            return None
        chunks = self.index.chunks_of(paper_id)
        sections: dict[str, int] = {}
        for c in chunks:
            sections[c.section or "—"] = sections.get(c.section or "—", 0) + 1
        abstract = p.abstract or next((c.text for c in chunks if c.section == "Abstract"), "")
        return {**p.to_dict(), "abstract": abstract, "sections": sections,
                "chunks": [c.to_dict() for c in chunks],
                "study_row": ExtractionAgent(self.index, self.gateway()).study_row(p)}

    def compare(self, paper_ids: list[str]) -> list[dict]:
        ext = ExtractionAgent(self.index, self.gateway())
        return [ext.study_row(self.index.papers[pid]) for pid in paper_ids if pid in self.index.papers]

    def runs(self, limit: int = 50) -> list[dict]:
        return self.index.store.list_runs(limit)

    def run(self, run_id: int) -> Optional[dict]:
        return self.index.store.get_run(run_id)

    # --------------------------------------------------------------- évaluation
    def evaluate(self, benchmark_path: str, modes: Optional[list[str]] = None, k: int = 5) -> dict:
        from .evaluation.runner import run_benchmark
        return run_benchmark(self, benchmark_path, modes or list(MODES), k)

    def load_sample_corpus(self, directory: str = "data/sample_corpus") -> dict:
        d = Path(directory)
        return self.ingest_directory(str(d), bib=str(d / "papers.bib") if (d / "papers.bib").exists() else None)
