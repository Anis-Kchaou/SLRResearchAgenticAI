"""Agent d'extraction : preuves verbatim (citations) + lignes de tableau comparatif d'études."""
from __future__ import annotations

import re
from typing import Optional

from ..glossary import analyze_query, detect_facets, text_covers_facet
from ..index.hybrid_index import HybridIndex
from ..llm import LLMGateway
from ..models import Chunk, Evidence, Paper, ScoredChunk
from ..text import content_terms, sentences

METHOD_LABELS = [
    (r"convolution|\bcnn\b|resnet", "CNN"), (r"transformer|\bvit\b|self-attention", "Transformer"),
    (r"hybrid", "Hybride CNN-attention"), (r"distill", "Distillation"),
    (r"mixup|cutmix|randaugment|augmentation", "Augmentation de données"),
    (r"contrastive|self-supervised", "Auto-supervisé"),
]
DATASET_RE = re.compile(r"\b(ImageNet-\d+|CIFAR-\d+(?:-C)?|MNIST|ImageNet|COCO|GLUE|SQuAD|CelebA)\b")
PERCENT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s?%")
METRIC_PATTERNS = [(r"top-1 accuracy|accuracy", "Accuracy"), (r"latency", "Latence"), (r"throughput", "Débit"),
                   (r"kilowatt|kwh", "kWh"), (r"gpu hours", "Heures GPU"), (r"co2|carbon", "CO2")]
LIMIT_RE = re.compile(r"limit|drawback|restricted|only|sensitive|expensive|weaker|not tested|requires|depends", re.I)


class ExtractionAgent:
    min_sentence_coverage = 0.25
    relative_keep = 0.75

    def __init__(self, index: HybridIndex, llm: LLMGateway):
        self.index, self.llm = index, llm

    def extract(self, question: str, facets: list[str], chunks: list[ScoredChunk], max_per_chunk: int = 1) -> list[Evidence]:
        """Pour chaque chunk retenu, garde la/les phrase(s) les plus proches de la question (verbatim)."""
        info = analyze_query(question)
        q_terms = set(info.terms)
        prompt = f"Question: {question}\nExtrais les citations exactes qui répondent (JSON)."
        self.llm.ask_json("extraction", "Tu extrais des preuves verbatim avec citations.", prompt, lambda: [])
        q_list = list(info.terms)
        wanted = [f for f in facets if f != "general"]
        candidates: list[tuple[float, ScoredChunk, str]] = []
        for sc in chunks:
            sents = sentences(sc.chunk.text)
            scored = []
            for pos, s in enumerate(sents):
                body = set(content_terms(s)) | set(content_terms(sc.chunk.section))
                cov = self.index.coverage(q_list, body, set(content_terms(sc.chunk.title)))
                if wanted and cov > 0:           # RQ à facettes : on favorise les phrases qui portent la facette
                    cov = 0.6 * cov + 0.4 * (1.0 if any(text_covers_facet(s, f) for f in wanted) else 0.0)
                scored.append((cov, -pos, s))
            scored.sort(reverse=True)
            for cov, _, s in scored[:max_per_chunk]:
                candidates.append((cov, sc, s))
        if not candidates:
            return []
        best = max(c[0] for c in candidates)
        keep_min = max(self.min_sentence_coverage, self.relative_keep * best)
        out: list[Evidence] = []
        for cov, sc, s in candidates:
            if cov < keep_min:
                continue
            facet = next((f for f in facets if f != "general" and text_covers_facet(s, f)), "general")
            out.append(Evidence(sc.chunk.chunk_id, sc.chunk.paper_id, sc.chunk.page, s, facet, round(cov, 4)))
        out.sort(key=lambda e: (-e.score, e.chunk_id))
        return out

    # --- tableau comparatif
    def study_row(self, paper: Paper) -> dict:
        chunks = self.index.chunks_of(paper.paper_id)
        text = " ".join(c.text for c in chunks) or paper.abstract
        head = f"{paper.title} " + " ".join(c.text for c in chunks if c.section in ("Abstract", "Methodology")) or paper.title
        methods = [label for pat, label in METHOD_LABELS if re.search(pat, head, re.I)]
        datasets = sorted(set(DATASET_RE.findall(text)), key=lambda d: text.find(d))
        result = ""
        for s in sentences(text):
            if re.search(r"accuracy|top-1", s, re.I) and PERCENT_RE.search(s):
                result = f"{PERCENT_RE.search(s).group(1)} %"
                break
        limits = ""
        for c in chunks:
            if c.section == "Limitations":
                limits = (sentences(c.text) or [c.text])[0]
                break
        if not limits:
            limits = next((s for s in sentences(text) if LIMIT_RE.search(s)), "")
        metrics = [label for pat, label in METRIC_PATTERNS if re.search(pat, text, re.I)]
        return {"paper_id": paper.paper_id, "title": paper.title, "year": paper.year,
                "metrics": ", ".join(metrics) or "—", "method": ", ".join(methods) or "—", "dataset": ", ".join(datasets[:3]) or "—",
                "result": result or "—", "limits": limits or "—"}


def find_result_conflicts(rows: list[dict]) -> list[str]:
    """Contradictions simples : même méthode + même dataset mais résultats écartés de > 1 point."""
    notes = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if a["method"] == b["method"] and a["dataset"] == b["dataset"] and a["method"] != "—" and a["dataset"] != "—":
                try:
                    ra, rb = float(a["result"].split()[0]), float(b["result"].split()[0])
                except (ValueError, IndexError):
                    continue
                if abs(ra - rb) > 1.0:
                    notes.append(f"{a['title']} ({a['result']}) vs {b['title']} ({b['result']}) — même méthode et dataset ({a['dataset']})")
    return notes
