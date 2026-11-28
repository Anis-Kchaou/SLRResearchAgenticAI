"""Exécute le benchmark pour les 4 modes RAG (fixe / hybride / agentique / agentique+reranking)."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from statistics import mean
from typing import Optional

from ..agents.verifier import EvidenceVerifier
from ..models import ABSTAIN_EN, ABSTAIN_FR
from .benchmark import BenchmarkItem, load_benchmark
from .metrics import (completeness, facet_coverage, mrr, ndcg_at_k, precision_at_k, recall_at_k,
                      relevant_docs_found)


def evaluate_item(service, item: BenchmarkItem, mode: str, k: int = 5) -> dict:
    t0 = time.perf_counter()
    res = service.ask(item.question, mode, log=False)
    latency = time.perf_counter() - t0
    rq = res["rqs"][0]
    retrieved = rq["retrieved"][:k]
    ranked = [(sc["chunk"]["paper_id"], sc["chunk"]["page"]) for sc in retrieved]
    texts = [sc["chunk"]["text"] for sc in retrieved]
    relevant = set(item.relevant)
    abstained = bool(res["abstained"])
    row = {"id": item.id, "mode": mode, "language": item.language, "difficulty": item.difficulty,
           "answerable": item.answerable, "abstained": abstained,
           "abstention_correct": abstained == (not item.answerable),
           "llm_calls": res["budget"]["llm_calls"], "tokens": res["budget"]["tokens"],
           "searches": res["budget"]["searches"], "latency_s": round(latency, 5)}
    if item.answerable:
        row.update({"precision_at_k": precision_at_k(ranked, relevant, k), "recall_at_k": recall_at_k(ranked, relevant, k),
                    "mrr": mrr(ranked, relevant), "ndcg_at_k": ndcg_at_k(ranked, relevant, k),
                    "doc_recall": relevant_docs_found(ranked, relevant, k),
                    "facet_coverage": facet_coverage(texts, item.facets),
                    "completeness": 0.0 if abstained else completeness(res["answer_text"], item.expected_keywords)})
    # Génération : vérification identique pour TOUS les modes (indépendante du vérificateur du pipeline)
    if not abstained:
        v = EvidenceVerifier(service.index, service.settings.grounding_threshold).verify_text(res["answer_text"])
        row.update({"citation_accuracy": v.citation_accuracy, "hallucination_rate": v.hallucination_rate,
                    "faithfulness": v.faithfulness})
    return row


def aggregate(rows: list[dict]) -> dict:
    def avg(key: str, subset: Optional[list[dict]] = None) -> Optional[float]:
        vals = [r[key] for r in (subset if subset is not None else rows) if key in r]
        return round(mean(vals), 4) if vals else None

    unans = [r for r in rows if not r["answerable"]]
    ans = [r for r in rows if r["answerable"]]
    return {"n": len(rows),
            **{m: avg(m, ans) for m in ("precision_at_k", "recall_at_k", "mrr", "ndcg_at_k", "doc_recall", "facet_coverage", "completeness")},
            **{m: avg(m) for m in ("citation_accuracy", "hallucination_rate", "faithfulness")},
            "abstention_accuracy": avg("abstention_correct"),
            "correct_abstention_rate": round(mean(r["abstained"] for r in unans), 4) if unans else None,
            "false_abstention_rate": round(mean(r["abstained"] for r in ans), 4) if ans else None,
            "avg_llm_calls": avg("llm_calls"), "avg_tokens": avg("tokens"), "avg_searches": avg("searches"),
            "avg_latency_s": avg("latency_s")}


def run_benchmark(service, benchmark_path: str, modes: list[str], k: int = 5, out_dir: Optional[str] = None) -> dict:
    items = load_benchmark(benchmark_path)
    per_item = [evaluate_item(service, it, m, k) for m in modes for it in items]
    summary = {m: aggregate([r for r in per_item if r["mode"] == m]) for m in modes}
    result = {"k": k, "n_questions": len(items), "summary": summary, "per_item": per_item,
              "markdown": to_markdown(summary, k)}
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (out / "eval_report.md").write_text(result["markdown"], encoding="utf-8")
        with open(out / "eval_per_item.csv", "w", newline="", encoding="utf-8") as fh:
            cols = sorted({c for r in per_item for c in r}, key=lambda c: (c not in ("id", "mode"), c))
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(per_item)
    return result


LABELS = [("precision_at_k", "Precision@k"), ("recall_at_k", "Recall@k"), ("mrr", "MRR"), ("ndcg_at_k", "nDCG@k"),
          ("doc_recall", "Doc recall"), ("facet_coverage", "Facet coverage"), ("completeness", "Completeness"),
          ("citation_accuracy", "Citation accuracy"), ("hallucination_rate", "Hallucination rate"),
          ("faithfulness", "Faithfulness"), ("correct_abstention_rate", "Correct abstention"),
          ("false_abstention_rate", "False abstention"), ("avg_llm_calls", "LLM calls / q"),
          ("avg_tokens", "Tokens / q"), ("avg_searches", "Searches / q"), ("avg_latency_s", "Latency (s)")]


def to_markdown(summary: dict, k: int) -> str:
    modes = list(summary)
    lines = [f"# Évaluation comparative (k={k})", "", "| Métrique | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
    for key, label in LABELS:
        vals = ["—" if summary[m].get(key) is None else str(summary[m][key]) for m in modes]
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    lines += ["", "> Les résultats dépendent du fournisseur LLM configuré ; en mode `offline`, la génération est extractive et déterministe. "
              "Le corpus de démonstration est synthétique : ces métriques valident le pipeline, mais ne constituent pas une évaluation scientifique sur un corpus réel."]
    return "\n".join(lines) + "\n"
