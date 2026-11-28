"""Import CSV de métadonnées. Colonnes reconnues : paper_id,title,authors,year,doi,abstract,source,
study_type,domain,url,file (séparateur d'auteurs : ';' ou ' and ')."""
from __future__ import annotations

import csv
import re

from ..models import Paper
from .bibtex import split_authors


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:50] or "paper"


def load_csv(path) -> list[Paper]:
    papers: list[Paper] = []
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        for i, row in enumerate(csv.DictReader(fh), start=1):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
            title = row.get("title", "")
            if not title:
                continue
            year = int(row["year"][:4]) if row.get("year", "")[:4].isdigit() else None
            papers.append(Paper(
                paper_id=row.get("paper_id") or _slug(title) or f"csv_{i}", title=title,
                authors=split_authors(row.get("authors", "")), year=year, doi=row.get("doi") or None,
                abstract=row.get("abstract", ""), source=row.get("source") or "csv",
                study_type=row.get("study_type", ""), domain=row.get("domain", ""),
                url=row.get("url", ""), path=row.get("file", "")))
    return papers
