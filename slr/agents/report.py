"""Rapport final : réponses par RQ + citations, tableau comparatif, tendances, lacunes, recommandations."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ..index.hybrid_index import HybridIndex
from ..models import abstain_message
from .extraction import ExtractionAgent, find_result_conflicts

L = {
    "fr": {"title_review": "Revue systématique", "title_qa": "Réponse", "mode": "Mode", "passages": "passages",
           "table": "Tableau comparatif des études", "methods": "Méthodes utilisées", "datasets": "Datasets",
           "metrics": "Métriques", "adv": "Avantages et limites", "conflicts": "Contradictions entre études",
           "none_conflict": "Aucune contradiction détectée automatiquement.", "trends": "Tendances de recherche",
           "gaps": "Lacunes scientifiques", "recos": "Recommandations pour de futures recherches (suggestions automatiques)",
           "prisma": "Flux de sélection (screening)", "verif": "Ancrage vérifié", "claims": "affirmations",
           "abstain_rq": "Question non couverte par le corpus", "budget": "Budget épuisé : résultat partiel.",
           "cols": ["Article", "Année", "Méthode", "Dataset", "Résultat", "Limites"], "unverified": "non vérifié (mode sans vérificateur)",
           "dropped": "affirmation(s) non fondée(s) retirée(s)"},
    "en": {"title_review": "Systematic review", "title_qa": "Answer", "mode": "Mode", "passages": "passages",
           "table": "Comparative table of studies", "methods": "Methods used", "datasets": "Datasets",
           "metrics": "Metrics", "adv": "Strengths and limitations", "conflicts": "Contradictions between studies",
           "none_conflict": "No contradiction automatically detected.", "trends": "Research trends",
           "gaps": "Scientific gaps", "recos": "Recommendations for future research (automatic suggestions)",
           "prisma": "Screening flow", "verif": "Verified grounding", "claims": "claims",
           "abstain_rq": "Question not covered by the corpus", "budget": "Budget exhausted: partial result.",
           "cols": ["Paper", "Year", "Method", "Dataset", "Result", "Limitations"], "unverified": "not verified (mode without verifier)",
           "dropped": "unsupported claim(s) removed"},
}
RECO = {
    "fr": {"cost": "Rapporter systématiquement le coût d'entraînement (heures GPU, kWh) à côté de la précision.",
           "robustness": "Évaluer la robustesse (corruptions, décalage de distribution) dans toutes les études.",
           "dataset": "Évaluer sur davantage de jeux de données et de domaines pour valider la généralisation.",
           "limitation": "Documenter explicitement les limites et réaliser des ablations.",
           "single_dataset": "Étendre l'évaluation au-delà d'un seul jeu de données et de plusieurs graines aléatoires.",
           "heavy": "Étudier des variantes plus économes (distillation, modèles hybrides) pour réduire le coût.",
           "uncovered": "Enrichir le corpus pour les questions non couvertes : "},
    "en": {"cost": "Systematically report training cost (GPU hours, kWh) next to accuracy.",
           "robustness": "Evaluate robustness (corruptions, distribution shift) in every study.",
           "dataset": "Evaluate on more datasets and domains to validate generalization.",
           "limitation": "Document limitations explicitly and run ablations.",
           "single_dataset": "Extend evaluation beyond a single dataset and several random seeds.",
           "heavy": "Study more efficient variants (distillation, hybrid models) to reduce cost.",
           "uncovered": "Enrich the corpus for uncovered questions: "},
}


@dataclass
class FinalReport:
    markdown: str
    language: str
    mode: str
    abstained: bool
    rqs: list[dict] = field(default_factory=list)
    table: list[dict] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    budget: dict = field(default_factory=dict)
    trace: list[dict] = field(default_factory=list)
    screening: dict = field(default_factory=dict)

    @property
    def answer_text(self) -> str:
        return "\n\n".join(r["answer"] for r in self.rqs if r.get("answer"))

    def to_dict(self) -> dict[str, Any]:
        return {"markdown": self.markdown, "language": self.language, "mode": self.mode, "abstained": self.abstained,
                "answer_text": self.answer_text, "rqs": self.rqs, "table": self.table, "gaps": self.gaps,
                "budget": self.budget, "trace": self.trace, "screening": self.screening}


class ReportBuilder:
    def __init__(self, index: HybridIndex, extractor: ExtractionAgent):
        self.index, self.extractor = index, extractor

    def build(self, state, budget_snapshot: dict) -> FinalReport:
        lang = state.language if state.language in L else "en"
        t = L[lang]
        rq_dicts, cited_papers, gaps, uncovered = [], [], [], []
        md = [f"# {t['title_review'] if state.topic else t['title_qa']} — {state.topic or state.question}",
              f"*{t['mode']} : {state.mode}*", ""]
        for rq_id, w in state.work.items():
            answer = w.answer.text if (w.answer and not w.abstained) else abstain_message(lang)
            if w.abstained or not w.answer:
                uncovered.append(rq_id)
            for e in w.evidence:
                if not w.abstained and e.paper_id not in cited_papers:
                    cited_papers.append(e.paper_id)
            gaps += [f"{rq_id}: {f}" for f in w.missing_facets]
            v = w.verification
            if state.mode in ("agentic", "agentic_rerank"):
                verif = (f"{t['verif']} : {sum(1 for c in v['claims'] if c['supported'])}/{len(v['claims'])} {t['claims']}"
                         + (f" ; {w.dropped_claims} {t['dropped']}" if w.dropped_claims else "")) if v else ""
            else:
                verif = t["unverified"]
            md += [f"## {rq_id} — {w.rq.text}", answer]
            if w.abstained and w.abstain_reason:
                md.append(f"\n*{t['abstain_rq']} ({w.abstain_reason}).*")
            if verif and not w.abstained:
                md.append(f"\n*{verif}*")
            md.append("")
            rq_dicts.append({"rq_id": rq_id, "question": w.rq.text, "facets": w.rq.facets, "answer": answer,
                             "abstained": w.abstained, "abstain_reason": w.abstain_reason, "status": w.status,
                             "missing_facets": w.missing_facets, "evidence": [e.to_dict() for e in w.evidence],
                             "retrieved": [sc.to_dict() for sc in w.retrieved], "grades": w.grades,
                             "verification": w.verification, "dropped_claims": w.dropped_claims, "rounds": w.rounds})
        rows = []
        for pid in cited_papers:
            paper = self.index.papers.get(pid)
            if paper:
                rows.append(self.extractor.study_row(paper))
        if len(rows) >= 2:
            md += self._analysis(rows, t, lang, gaps)
        if state.decisions:
            c = Counter(d["decision"] for d in state.decisions)
            md += [f"## {t['prisma']}", f"- identified: {len(state.candidates)} · include: {c.get('include', 0)} · "
                   f"duplicate: {c.get('duplicate', 0)} · exclude: {c.get('exclude', 0)}", ""]
        if state.budget_exhausted:
            md += [f"> {t['budget']}"]
        report = FinalReport("\n".join(md).strip() + "\n", lang, state.mode,
                             abstained=all(r["abstained"] for r in rq_dicts) if rq_dicts else True, rqs=rq_dicts,
                             table=rows, gaps=gaps, budget=budget_snapshot, trace=state.trace,
                             screening={"counts": dict(Counter(d["decision"] for d in state.decisions)),
                                        "decisions": state.decisions})
        return report

    def _analysis(self, rows: list[dict], t: dict, lang: str, gaps: list[str]) -> list[str]:
        md = [f"## {t['table']}", "| " + " | ".join(t["cols"]) + " |", "|" + "---|" * len(t["cols"])]
        for r in rows:
            md.append(f"| {r['title']} | {r['year'] or '—'} | {r['method']} | {r['dataset']} | {r['result']} | {r['limits']} |")
        methods = Counter(m.strip() for r in rows for m in r["method"].split(",") if m.strip() and m.strip() != "—")
        datasets = Counter(d.strip() for r in rows for d in r["dataset"].split(",") if d.strip() and d.strip() != "—")
        metrics = Counter(m.strip() for r in rows for m in r.get("metrics", "").split(",") if m.strip() and m.strip() != "—")
        md += ["", f"## {t['methods']}", ", ".join(f"{k} (×{v})" for k, v in methods.most_common()) or "—",
               "", f"## {t['datasets']}", ", ".join(f"{k} (×{v})" for k, v in datasets.most_common()) or "—",
               "", f"## {t['metrics']}", ", ".join(f"{k} (×{v})" for k, v in metrics.most_common()) or "—",
               "", f"## {t['adv']}"]
        for r in rows:
            md.append(f"- **{r['title']}** — {r['result']} ; {r['limits']}")
        conflicts = find_result_conflicts(rows)
        md += ["", f"## {t['conflicts']}"] + ([f"- {c}" for c in conflicts] or [t["none_conflict"]])
        years = sorted(r["year"] for r in rows if r["year"])
        if years:
            by_year = Counter(years)
            md += ["", f"## {t['trends']}", f"{years[0]}–{years[-1]} : " + ", ".join(f"{y}: {n}" for y, n in sorted(by_year.items()))]
        reco = RECO[lang]
        suggestions: list[str] = []
        gap_names = {g.split(": ", 1)[1] for g in gaps}
        for f in ("cost", "robustness", "dataset", "limitation"):
            if f in gap_names:
                suggestions.append(reco[f])
        lim_blob = " ".join(r["limits"].lower() for r in rows)
        if "single" in lim_blob or "one dataset" in lim_blob or "limited dataset" in lim_blob:
            suggestions.append(reco["single_dataset"])
        if any(w in lim_blob for w in ("cost is high", "gpu hours", "expensive", "total training cost")):
            suggestions.append(reco["heavy"])
        md += ["", f"## {t['gaps']}"] + ([f"- {g}" for g in gaps] or ["—"])
        md += ["", f"## {t['recos']}"] + ([f"- {s}" for s in dict.fromkeys(suggestions)] or ["—"]) + [""]
        return md
