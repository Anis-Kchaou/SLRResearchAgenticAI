"""Parseur BibTeX minimal (sans dépendance) : accolades imbriquées, guillemets, champs multiples."""
from __future__ import annotations

import re

from ..models import Paper


def _read_braced(s: str, i: int) -> tuple[str, int]:
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    return s[i + 1:], len(s)


def parse_bibtex(text: str) -> list[dict]:
    entries: list[dict] = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        etype, key = m.group(1).lower(), m.group(2)
        if etype in ("comment", "string", "preamble"):
            continue
        i = m.end()
        fields: dict[str, str] = {"_type": etype, "_key": key}
        n = len(text)
        while i < n:
            while i < n and text[i] in " \t\r\n,":
                i += 1
            if i >= n or text[i] == "}" or text[i] == "@":
                break
            fm = re.match(r"([A-Za-z_\-]+)\s*=\s*", text[i:])
            if not fm:
                break
            name = fm.group(1).lower()
            i += fm.end()
            if i < n and text[i] == "{":
                val, i = _read_braced(text, i)
            elif i < n and text[i] == '"':
                j = text.find('"', i + 1)
                while j != -1 and text[j - 1] == "\\":
                    j = text.find('"', j + 1)
                val, i = text[i + 1:(j if j != -1 else n)], (j + 1 if j != -1 else n)
            else:
                vm = re.match(r"[^,}\s]+", text[i:])
                val = vm.group(0) if vm else ""
                i += len(val)
            fields[name] = re.sub(r"\s+", " ", val.replace("{", "").replace("}", "")).strip()
        entries.append(fields)
    return entries


def split_authors(raw: str) -> list[str]:
    if not raw:
        return []
    parts = re.split(r"\s+and\s+|;", raw)
    out = []
    for p in parts:
        p = p.strip()
        if "," in p:                                             # "Nom, Prénom" -> "Prénom Nom"
            last, first = [x.strip() for x in p.split(",", 1)]
            p = f"{first} {last}".strip()
        if p:
            out.append(p)
    return out


def entries_to_papers(entries: list[dict], source: str = "bibtex") -> list[Paper]:
    papers = []
    for e in entries:
        year = None
        if e.get("year", "").strip()[:4].isdigit():
            year = int(e["year"].strip()[:4])
        papers.append(Paper(
            paper_id=e["_key"], title=e.get("title", e["_key"]), authors=split_authors(e.get("author", "")),
            year=year, doi=(e.get("doi") or None), abstract=e.get("abstract", ""), source=source,
            study_type=e.get("study_type", e.get("type", "")), domain=e.get("domain", e.get("keywords", "")),
            url=e.get("url", ""), path=e.get("file", "")))
    return papers


def load_bibtex(path) -> list[Paper]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return entries_to_papers(parse_bibtex(fh.read()))
