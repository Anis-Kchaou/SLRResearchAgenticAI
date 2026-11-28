"""Agent de recherche (boucle ReAct) sur OpenAlex, Crossref, Semantic Scholar (+ corpus local hors-ligne).

ReAct = Thought -> Action (appel d'une source) -> Observation, répété tant que le nombre de
résultats est insuffisant et que le budget de recherches le permet.
"""
from __future__ import annotations

import re
import urllib.parse
from typing import Callable, Optional, Protocol

from ..config import Settings
from ..index.hybrid_index import HybridIndex
from ..models import Paper
from ..net import NetworkError, http_get_json
from ..orchestration.budget import Budget, BudgetExceeded
from ..text import content_terms, unique

JsonFetcher = Callable[[str, float], dict]


class SearchClient(Protocol):
    name: str

    def search(self, query: str, limit: int) -> list[Paper]: ...


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:60]


class OpenAlexClient:
    name = "openalex"

    def __init__(self, mailto: str = "", timeout: float = 15.0, fetch: JsonFetcher = http_get_json):
        self.mailto, self.timeout, self.fetch = mailto, timeout, fetch

    def search(self, query: str, limit: int = 10) -> list[Paper]:
        url = "https://api.openalex.org/works?" + urllib.parse.urlencode(
            {"search": query, "per-page": limit, **({"mailto": self.mailto} if self.mailto else {})})
        out = []
        for w in self.fetch(url, self.timeout).get("results", []):
            inv = w.get("abstract_inverted_index") or {}
            words = sorted(((pos, word) for word, poss in inv.items() for pos in poss))
            doi = (w.get("doi") or "").replace("https://doi.org/", "") or None
            title = w.get("title") or w.get("display_name") or ""
            out.append(Paper(paper_id=_slug(doi or title), title=title, year=w.get("publication_year"), doi=doi,
                             authors=[a.get("author", {}).get("display_name", "") for a in w.get("authorships", [])],
                             abstract=" ".join(word for _, word in words), source="openalex", url=w.get("id", "")))
        return out


class CrossrefClient:
    name = "crossref"

    def __init__(self, mailto: str = "", timeout: float = 15.0, fetch: JsonFetcher = http_get_json):
        self.mailto, self.timeout, self.fetch = mailto, timeout, fetch

    def search(self, query: str, limit: int = 10) -> list[Paper]:
        url = "https://api.crossref.org/works?" + urllib.parse.urlencode(
            {"query": query, "rows": limit, **({"mailto": self.mailto} if self.mailto else {})})
        out = []
        for it in self.fetch(url, self.timeout).get("message", {}).get("items", []):
            title = (it.get("title") or [""])[0]
            parts = (it.get("issued", {}).get("date-parts") or [[None]])[0]
            abstract = re.sub(r"<[^>]+>", " ", it.get("abstract", ""))
            out.append(Paper(paper_id=_slug(it.get("DOI") or title), title=title,
                             authors=[f"{a.get('given', '')} {a.get('family', '')}".strip() for a in it.get("author", [])],
                             year=parts[0] if parts and isinstance(parts[0], int) else None, doi=it.get("DOI"),
                             abstract=re.sub(r"\s+", " ", abstract).strip(), source="crossref", url=it.get("URL", "")))
        return out


class SemanticScholarClient:
    name = "semanticscholar"

    def __init__(self, timeout: float = 15.0, fetch: JsonFetcher = http_get_json):
        self.timeout, self.fetch = timeout, fetch

    def search(self, query: str, limit: int = 10) -> list[Paper]:
        url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(
            {"query": query, "limit": limit, "fields": "title,year,authors,externalIds,abstract,url"})
        out = []
        for it in self.fetch(url, self.timeout).get("data", []):
            doi = (it.get("externalIds") or {}).get("DOI")
            out.append(Paper(paper_id=_slug(doi or it.get("title", "")), title=it.get("title", ""), year=it.get("year"),
                             authors=[a.get("name", "") for a in it.get("authors", [])], doi=doi,
                             abstract=it.get("abstract") or "", source="semanticscholar", url=it.get("url", "")))
        return out


class LocalPaperSearch:
    """Recherche BM25 sur titres+résumés des papiers déjà présents dans l'index (mode hors-ligne)."""
    name = "local"

    def __init__(self, index: HybridIndex):
        self.index = index

    def search(self, query: str, limit: int = 10) -> list[Paper]:
        q = set(content_terms(query))
        scored = []
        for p in self.index.papers.values():
            terms = set(content_terms(p.title + " " + p.abstract + " " + " ".join(c.text for c in self.index.chunks_of(p.paper_id)[:2])))
            s = len(q & terms)
            if s:
                scored.append((-s, p.paper_id, p))
        scored.sort()
        return [p for _, _, p in scored[:limit]]


def default_clients(settings: Settings, index: HybridIndex) -> list[SearchClient]:
    clients: list[SearchClient] = [LocalPaperSearch(index)]
    if settings.enable_online_search:
        clients += [OpenAlexClient(settings.contact_email, settings.http_timeout_s),
                    CrossrefClient(settings.contact_email, settings.http_timeout_s),
                    SemanticScholarClient(settings.http_timeout_s)]
    return clients


class SearchAgent:
    def __init__(self, clients: list[SearchClient], budget: Budget, min_results: int = 5, per_source: int = 10,
                 progress_callback: Optional[Callable[[dict], None]] = None):
        self.clients, self.budget = clients, budget
        self.min_results, self.per_source = min_results, per_source
        self.progress_callback = progress_callback
        self.trace: list[dict] = []

    def _emit_tool(self, status: str, tool: str, message: str) -> None:
        if self.progress_callback is not None:
            self.progress_callback({
                "status": status,
                "node": "search",
                "tool": tool,
                "message": message,
            })

    def run(self, queries: list[str]) -> list[Paper]:
        found: dict[str, Paper] = {}
        for query in unique(queries):
            for client in self.clients:
                if len(found) >= self.min_results * 3:
                    break
                tool = {
                    "local": "Corpus local (BM25)",
                    "openalex": "OpenAlex API",
                    "crossref": "Crossref API",
                    "semanticscholar": "Semantic Scholar API",
                }.get(client.name, client.name)
                self.trace.append({"thought": f"chercher « {query} » via {client.name}", "action": client.name})
                try:
                    self.budget.charge_search()
                except BudgetExceeded as exc:
                    self.trace.append({"observation": str(exc)})
                    return list(found.values())
                self._emit_tool("tool_started", tool, f"Recherche de « {query} » via {tool}.")
                try:
                    results = client.search(query, self.per_source)
                except (NetworkError, ValueError, KeyError) as exc:                 # source indisponible : on continue
                    self.trace.append({"observation": f"{client.name} indisponible : {exc}"})
                    self._emit_tool(
                        "tool_failed",
                        tool,
                        f"{tool} indisponible ({type(exc).__name__}: {exc}) ; passage à la source suivante.",
                    )
                    continue
                for p in results:
                    found.setdefault(p.paper_id, p)
                self.trace.append({"observation": f"{len(results)} résultat(s) ; total {len(found)}"})
                self._emit_tool(
                    "tool_completed",
                    tool,
                    f"{tool} a retourné {len(results)} article(s) ; {len(found)} candidat(s) uniques.",
                )
            if len(found) >= self.min_results:
                break
        return list(found.values())
