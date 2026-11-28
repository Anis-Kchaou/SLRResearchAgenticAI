"""Détection des sections et découpage en chunks avec métadonnées (page, section, DOI…)."""
from __future__ import annotations

import re

from ..config import Settings
from ..models import Chunk, Paper
from ..security import sanitize_text
from ..text import sentences, word_count

KNOWN_SECTIONS = {
    "abstract": "Abstract", "introduction": "Introduction", "background": "Background",
    "related work": "Related work", "methodology": "Methodology", "methods": "Methodology",
    "method": "Methodology", "materials and methods": "Methodology", "experiments": "Experiments",
    "results": "Results", "results and discussion": "Results", "discussion": "Discussion",
    "limitations": "Limitations", "conclusion": "Conclusion", "conclusions": "Conclusion",
    "references": "References", "bibliography": "References", "acknowledgments": "Acknowledgments",
    "acknowledgements": "Acknowledgments",
}
DROP_SECTIONS = {"References", "Acknowledgments"}
_MD_HEAD = re.compile(r"^#{1,4}\s+(.+?)\s*$")
_NUM_HEAD = re.compile(r"^\d+(?:\.\d+)*\.?\s+([A-Z][A-Za-z ,&-]{2,60})$")


def heading_of(line: str) -> str | None:
    s = line.strip()
    if not s or len(s) > 70:
        return None
    m = _MD_HEAD.match(s)
    cand = m.group(1) if m else None
    if cand is None:
        m2 = _NUM_HEAD.match(s)
        cand = m2.group(1) if m2 else (s if s.lower().rstrip(":") in KNOWN_SECTIONS else None)
    if cand is None:
        return None
    key = cand.lower().rstrip(":").strip()
    return KNOWN_SECTIONS.get(key, cand.strip()) if (m or key in KNOWN_SECTIONS or _NUM_HEAD.match(s)) else None


def split_sections(page_text: str, current: str = "") -> tuple[list[tuple[str, str]], str]:
    """Découpe le texte d'une page en segments (section, corps). Retourne aussi la section courante."""
    segments: list[tuple[str, list[str]]] = [(current, [])]
    for line in page_text.splitlines():
        h = heading_of(line)
        if h is not None:
            current = h
            segments.append((current, []))
        elif line.strip():
            segments[-1][1].append(line.strip())
    out = [(sec, " ".join(body)) for sec, body in segments if body]
    return out, current


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Découpage par phrases, bornes en mots, avec chevauchement."""
    sents = []
    for s in sentences(text):
        words = s.split()
        if len(words) > size:                                    # phrase géante : coupe dure
            sents.extend(" ".join(words[i:i + size]) for i in range(0, len(words), size))
        else:
            sents.append(s)
    chunks: list[str] = []
    cur: list[str] = []
    cur_words = 0
    for s in sents:
        w = word_count(s)
        if cur and cur_words + w > size:
            chunks.append(" ".join(cur))
            tail: list[str] = []
            tw = 0
            for prev in reversed(cur):                           # chevauchement
                if tw + word_count(prev) > overlap:
                    break
                tail.insert(0, prev)
                tw += word_count(prev)
            cur, cur_words = tail, tw
        cur.append(s)
        cur_words += w
    if cur:
        chunks.append(" ".join(cur))
    # évite un dernier chunk uniquement composé du chevauchement
    if len(chunks) >= 2 and chunks[-1] in chunks[-2]:
        chunks.pop()
    return chunks


def chunk_paper(paper: Paper, pages: list[str], settings: Settings) -> tuple[list[Chunk], list[dict]]:
    """Retourne (chunks, alertes_securite)."""
    chunks: list[Chunk] = []
    alerts: list[dict] = []
    section = ""
    for page_no, page_text in enumerate(pages, start=1):
        segments, section = split_sections(page_text, section)
        idx = 0
        for sec, body in segments:
            if sec in DROP_SECTIONS:
                continue
            body, flagged = sanitize_text(body)
            for f in flagged:
                alerts.append({"paper_id": paper.paper_id, "page": page_no, "excerpt": f})
            if not body:
                continue
            for piece in chunk_text(body, settings.chunk_words, settings.chunk_overlap):
                chunks.append(Chunk(
                    chunk_id=f"{paper.paper_id}_p{page_no}_c{idx}", paper_id=paper.paper_id,
                    title=paper.title, text=piece, page=page_no, section=sec, authors=list(paper.authors),
                    year=paper.year, doi=paper.doi, source=paper.source, study_type=paper.study_type,
                    domain=paper.domain, quality=paper.quality))
                idx += 1
    return chunks, alerts
