"""Fixtures partagées : générateur de PDF minimal (sans dépendance) et service pré-chargé."""
from __future__ import annotations

from pathlib import Path

from slr.service import SLRService

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample_corpus"
BENCH = ROOT / "data" / "benchmark" / "benchmark.json"


def make_pdf(pages: list[str]) -> bytes:
    """Construit un PDF valide (police Helvetica) dont chaque élément de `pages` est le texte d'une page."""
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objs: list[bytes | None] = [b"<< /Type /Catalog /Pages 2 0 R >>", None,
                                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for i, text in enumerate(pages):
        page_no, content_no = 4 + 2 * i, 5 + 2 * i
        kids.append(f"{page_no} 0 R")
        stream = "BT /F1 12 Tf 50 750 Td " + "".join(f"({esc(l)}) Tj 0 -16 Td " for l in text.split("\n")) + "ET"
        objs.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_no} 0 R "
                     f"/Resources << /Font << /F1 3 0 R >> >> >>").encode())
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream".encode())
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>".encode()
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode() + b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def sample_service() -> SLRService:
    svc = SLRService.in_memory(llm_provider="offline")
    svc.load_sample_corpus(str(SAMPLE))
    return svc


try:
    import pypdf  # noqa: F401
    HAS_PYPDF = True
except ImportError:                                           # pragma: no cover
    HAS_PYPDF = False
