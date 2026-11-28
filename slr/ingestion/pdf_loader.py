"""Extraction de texte par page (PDF via pypdf, .txt/.md avec \\f comme séparateur de pages) + nettoyage."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from ..config import Settings
from ..security import EmptyDocumentError, InvalidDocumentError, validate_file, validate_pdf_header

SUPPORTED = {".pdf", ".txt", ".md"}


def load_pages(path: str | Path, settings: Settings | None = None) -> list[str]:
    settings = settings or Settings()
    p = Path(path)
    validate_file(p, settings.max_pdf_mb)
    suffix = p.suffix.lower()
    if suffix not in SUPPORTED:
        raise InvalidDocumentError(f"Type de fichier non supporté : {suffix or p.name}")
    if suffix == ".pdf":
        pages = _read_pdf(p, settings)
    else:
        pages = p.read_text(encoding="utf-8", errors="replace").split("\f")
    pages = clean_pages(pages)
    if not any(pg.strip() for pg in pages):
        raise EmptyDocumentError(f"Aucun texte extractible (PDF scanné ? OCR requis) : {p.name}")
    return pages


def _read_pdf(path: Path, settings: Settings) -> list[str]:
    validate_pdf_header(path)
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as exc:                                   # pragma: no cover
        raise InvalidDocumentError("pypdf n'est pas installé (pip install pypdf)") from exc
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                ok = reader.decrypt("")
            except Exception:
                ok = 0
            if not ok:
                raise InvalidDocumentError(f"PDF chiffré (mot de passe requis) : {path.name}")
        n = len(reader.pages)
        if n > settings.max_pages:
            raise InvalidDocumentError(f"PDF trop long ({n} pages > {settings.max_pages}) : {path.name}")
        out = []
        for page in reader.pages:
            try:
                out.append(page.extract_text() or "")
            except Exception:                                     # page corrompue : on continue
                out.append("")
        return out
    except InvalidDocumentError:
        raise
    except (PdfReadError, Exception) as exc:
        raise InvalidDocumentError(f"PDF corrompu ou illisible ({path.name}) : {exc}") from exc


def clean_pages(pages: list[str]) -> list[str]:
    """Dé-césure, suppression des numéros de page et des en-têtes/pieds de page répétés."""
    pages = [_dehyphenate(p) for p in pages]
    if len(pages) >= 3:
        counts: Counter[str] = Counter()
        for pg in pages:
            seen = {_norm_line(l) for l in pg.splitlines() if l.strip()}
            counts.update(seen)
        repeated = {l for l, c in counts.items() if c >= max(3, int(0.6 * len(pages))) and 0 < len(l) < 80}
    else:
        repeated = set()
    out = []
    for pg in pages:
        lines = []
        for line in pg.splitlines():
            if _norm_line(line) in repeated or re.fullmatch(r"\s*(page\s*)?\d{1,4}\s*", line, re.I):
                continue
            lines.append(line.rstrip())
        out.append("\n".join(lines).strip())
    return out


def _dehyphenate(text: str) -> str:
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)


def _norm_line(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())
