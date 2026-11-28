"""Résolution DOI/URL -> métadonnées (Crossref) ; téléchargement borné et sûr de PDF/HTML."""
from __future__ import annotations

import re
import urllib.parse
from typing import Callable, Optional

from ..models import Paper
from ..net import NetworkError, http_get, http_get_json

_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+", re.I)


def extract_doi(text: str) -> Optional[str]:
    m = _DOI_RE.search(text.strip())
    return m.group(0).rstrip(".,;)") .lower() if m else None


def is_doi_or_url(text: str) -> bool:
    t = text.strip()
    return bool(extract_doi(t)) or t.lower().startswith(("http://", "https://"))


def strip_tags(html: str) -> str:
    html = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", html)
    html = re.sub(r"(?s)<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", html).strip()


def fetch_crossref(doi: str, mailto: str = "", timeout: float = 15.0,
                   fetch_json: Callable[[str, float], dict] = http_get_json) -> Paper:
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/")
    if mailto:
        url += "?mailto=" + urllib.parse.quote(mailto)
    msg = fetch_json(url, timeout).get("message", {})
    title = (msg.get("title") or [doi])[0]
    authors = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in msg.get("author", [])]
    parts = (msg.get("issued", {}).get("date-parts") or [[None]])[0]
    year = parts[0] if parts and isinstance(parts[0], int) else None
    abstract = strip_tags(msg.get("abstract", ""))
    return Paper(paper_id=re.sub(r"[^a-z0-9]+", "_", doi.lower()).strip("_"), title=title, authors=authors,
                 year=year, doi=doi, abstract=abstract, source="crossref", url=msg.get("URL", ""))


def download(url: str, timeout: float, max_bytes: int,
             fetch: Callable[..., tuple[bytes, str]] = http_get) -> tuple[bytes, str]:
    try:
        return fetch(url, timeout=timeout, max_bytes=max_bytes)
    except NetworkError:
        raise
