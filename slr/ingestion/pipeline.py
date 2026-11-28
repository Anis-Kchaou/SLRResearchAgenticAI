"""Pipeline d'ingestion : PDF/TXT -> texte -> nettoyage -> pages -> sections -> chunks -> index."""
from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from ..config import Settings
from ..index.hybrid_index import HybridIndex
from ..models import Chunk, Paper
from ..net import NetworkError, http_get
from ..security import EmptyDocumentError, InvalidDocumentError, UnsafeURLError
from .bibtex import load_bibtex
from .chunking import chunk_paper
from .csv_loader import load_csv
from .doi import extract_doi, fetch_crossref, strip_tags
from .pdf_loader import SUPPORTED, load_pages


@dataclass
class IngestReport:
    papers_added: int = 0
    chunks_added: int = 0
    skipped: list[dict] = field(default_factory=list)       # {"source":..., "reason":...}
    security_alerts: list[dict] = field(default_factory=list)
    paper_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"papers_added": self.papers_added, "chunks_added": self.chunks_added,
                "skipped": self.skipped, "security_alerts": self.security_alerts, "paper_ids": self.paper_ids}

    def merge(self, other: "IngestReport") -> None:
        self.papers_added += other.papers_added
        self.chunks_added += other.chunks_added
        self.skipped += other.skipped
        self.security_alerts += other.security_alerts
        self.paper_ids += other.paper_ids


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:60] or "paper"


class IngestionPipeline:
    def __init__(self, index: HybridIndex, settings: Optional[Settings] = None,
                 fetcher: Callable[..., tuple[bytes, str]] = http_get,
                 crossref: Callable[..., Paper] = fetch_crossref):
        self.index = index
        self.settings = settings or index.settings
        self.fetcher = fetcher
        self.crossref = crossref

    # --- fichiers locaux
    def ingest_file(self, path: str | Path, meta: Optional[Paper] = None) -> IngestReport:
        rep = IngestReport()
        p = Path(path)
        try:
            pages = load_pages(p, self.settings)
        except (InvalidDocumentError, EmptyDocumentError) as exc:
            rep.skipped.append({"source": p.name, "reason": str(exc)})
            return rep
        paper = meta or Paper(paper_id=slugify(p.stem), title=_guess_title(pages, p), source="upload")
        paper.path = str(p)
        return self._index_paper(paper, pages)

    def _index_paper(self, paper: Paper, pages: list[str]) -> IngestReport:
        rep = IngestReport()
        chunks, alerts = chunk_paper(paper, pages, self.settings)
        if not chunks:
            rep.skipped.append({"source": paper.paper_id, "reason": "aucun chunk exploitable"})
            return rep
        if not paper.abstract:
            paper.abstract = " ".join(c.text for c in chunks if c.section == "Abstract")
        new_paper = paper.paper_id not in self.index.papers
        self.index.add_paper(paper)
        added = self.index.add_chunks(chunks)
        rep.papers_added = int(new_paper)
        rep.chunks_added = added
        rep.security_alerts = alerts
        rep.paper_ids = [paper.paper_id]
        return rep

    def ingest_many(self, paths: list[str | Path], bib: str | Path | None = None,
                    csv_path: str | Path | None = None) -> IngestReport:
        metas: dict[str, Paper] = {}
        for src in (load_bibtex(bib) if bib else []) + (load_csv(csv_path) if csv_path else []):
            metas[src.paper_id] = src
            if src.path:
                metas[Path(src.path).stem] = src
        rep = IngestReport()
        for path in paths:
            p = Path(path)
            rep.merge(self.ingest_file(p, metas.get(p.stem)))
        return rep

    def ingest_directory(self, directory: str | Path, bib: str | Path | None = None,
                         csv_path: str | Path | None = None) -> IngestReport:
        files = sorted(f for f in Path(directory).iterdir() if f.suffix.lower() in SUPPORTED)
        return self.ingest_many(files, bib, csv_path)

    def ingest_metadata_only(self, papers: list[Paper]) -> IngestReport:
        """Papiers connus par leurs métadonnées (BibTeX/CSV/API) : on indexe le résumé (page 1)."""
        rep = IngestReport()
        for paper in papers:
            if paper.paper_id in self.index.papers and self.index.chunks_of(paper.paper_id):
                continue
            if not paper.abstract.strip():
                rep.skipped.append({"source": paper.paper_id, "reason": "pas de résumé ni de texte intégral"})
                continue
            rep.merge(self._index_paper(paper, ["## Abstract\n" + paper.abstract]))
        return rep

    # --- DOI / URL
    def ingest_doi_or_url(self, ref: str) -> IngestReport:
        rep = IngestReport()
        ref = ref.strip()
        try:
            if ref.lower().startswith(("http://", "https://")):
                data, ctype = self.fetcher(ref, timeout=self.settings.http_timeout_s,
                                           max_bytes=self.settings.http_max_bytes)
                if "pdf" in ctype.lower() or data[:5] == b"%PDF-":
                    with tempfile.TemporaryDirectory() as tmp:
                        f = Path(tmp) / (slugify(ref.split("/")[-1] or "download") + ".pdf")
                        f.write_bytes(data)
                        sub = self.ingest_file(f)
                    sub_paper = self.index.papers.get(sub.paper_ids[0]) if sub.paper_ids else None
                    if sub_paper:
                        sub_paper.url, sub_paper.source = ref, "url"
                        self.index.add_paper(sub_paper)
                    return sub
                text = strip_tags(data.decode("utf-8", errors="replace"))
                paper = Paper(paper_id=slugify(ref), title=ref, source="url", url=ref, doi=extract_doi(ref))
                return self._index_paper(paper, [text]) if text else _skip(rep, ref, "page vide")
            doi = extract_doi(ref)
            if not doi:
                return _skip(rep, ref, "ni DOI ni URL reconnus")
            paper = self.crossref(doi, mailto=self.settings.contact_email, timeout=self.settings.http_timeout_s)
            if not paper.abstract:
                return _skip(rep, ref, "métadonnées trouvées mais pas de résumé (texte intégral requis)")
            return self.ingest_metadata_only([paper])
        except (NetworkError, UnsafeURLError) as exc:
            return _skip(rep, ref, str(exc))


def _skip(rep: IngestReport, source: str, reason: str) -> IngestReport:
    rep.skipped.append({"source": source, "reason": reason})
    return rep


def _guess_title(pages: list[str], p: Path) -> str:
    for line in pages[0].splitlines():
        line = line.strip().lstrip("# ").strip()
        if 8 <= len(line) <= 160:
            return line
    return p.stem.replace("_", " ")
