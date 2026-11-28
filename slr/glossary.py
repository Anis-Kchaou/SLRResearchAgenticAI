"""Ressources linguistiques légères : glossaire FR->EN, synonymes, facettes.

Le glossaire remplace, en mode hors-ligne, la traduction par LLM ou un encodeur multilingue.
En production, activez `SLR_EMBEDDER=sentence-transformers` avec un modèle multilingue.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import STOPWORDS, content_terms, detect_language, stem, tokenize, unique

FR_EN = {
    "reseau": "network", "reseaux": "network", "neurones": "neural", "neurone": "neural",
    "convolutif": "convolutional", "convolutifs": "convolutional", "convolutionnel": "convolutional",
    "convolutionnels": "convolutional", "convolutionnelle": "convolutional",
    "convolutionnelles": "convolutional", "donnee": "data", "donnees": "data", "jeu": "dataset",
    "jeux": "dataset", "cout": "cost", "couts": "cost", "energetique": "energy", "energie": "energy",
    "consommation": "energy consumption", "limite": "limitation", "limites": "limitation",
    "limitations": "limitation", "avantage": "advantage", "avantages": "advantage",
    "methode": "method", "methodes": "method", "resultat": "result", "resultats": "result",
    "robustesse": "robustness", "robuste": "robust", "robustes": "robust", "apprentissage": "learning",
    "profond": "deep", "auto-supervise": "self-supervised", "autosupervise": "self-supervised",
    "etiquette": "label", "etiquettes": "label", "entrainement": "training", "entrainer": "train",
    "precision": "accuracy", "modele": "model", "modeles": "model", "hybride": "hybrid",
    "hybrides": "hybrid", "transformeur": "transformer", "transformeurs": "transformer",
    "comparaison": "comparison", "comparer": "compare", "meilleur": "best", "meilleure": "best",
    "petit": "small", "petits": "small", "petite": "small", "petites": "small", "carbone": "carbon",
    "latence": "latency", "decalage": "shift", "metrique": "metric", "metriques": "metric",
    "architectures": "architecture", "visuel": "vision", "visuels": "vision", "pre-entrainement": "pretraining",
    "pretraining": "pretraining", "etude": "study", "etudes": "study", "article": "paper",
    "articles": "paper", "taux": "rate",
}

SYNONYMS = {
    "cnn": "convolutional neural network",
    "transform": "attention vit self-attention",
    "cost": "energy gpu compute training",
    "accuracy": "top-1 performance",
    "limitation": "drawback weakness limited restricted",
    "robust": "corruption shift noise",
    "dataset": "benchmark images classes",
    "method": "approach architecture technique",
    "energy": "kwh carbon consumption",
    "latency": "inference time speed",
}

_GENERIC_RAW = [
    "study", "paper", "article", "corpus", "report", "reported", "across", "using", "used", "use",
    "compare", "comparison", "difference", "show", "list", "give", "describe", "explain", "tell",
    "main", "advantage", "benefit", "best", "rate", "related", "relate",
]
GENERIC_QUERY_WORDS = {stem(w) for w in _GENERIC_RAW}

# Mini-thésaurus de domaine (abréviations / formes proches). À remplacer par de vrais embeddings
# multilingues en production ; il compense l'absence d'encodeur sémantique en mode hors-ligne.
_ALIASES_RAW = {"cnn": ["convolutional"], "vit": ["transformer"], "method": ["methodology"], "energy": ["kwh"]}
ALIASES = {stem(k): [stem(a) for a in v] for k, v in _ALIASES_RAW.items()}


def alias_hit(term: str, termset: set) -> bool:
    return term in termset or any(a in termset for a in ALIASES.get(term, ()))

# Facettes : "triggers" (détection dans la question) et "evidence" (couverture dans les chunks).
FACETS: dict[str, dict[str, list[str]]] = {
    "method": {
        "triggers": ["method", "approach", "architecture", "technique", "algorithm", "strategy"],
        "evidence": ["method", "architecture", "convolutional", "transformer", "attention", "hybrid",
                     "distillation", "augmentation", "mixup", "cutmix", "contrastive", "self-supervised",
                     "pretraining", "residual", "encoder", "training"],
    },
    "dataset": {
        "triggers": ["dataset", "data", "benchmark", "corpus"],
        "evidence": ["dataset", "imagenet-100", "cifar-100", "images", "classes", "split", "labels"],
    },
    "metric": {
        "triggers": ["metric", "measure", "evaluate", "evaluation"],
        "evidence": ["metric", "accuracy", "top-1", "latency", "throughput", "kwh", "measured", "evaluation"],
    },
    "result": {
        "triggers": ["accuracy", "result", "performance", "score", "reach", "achieve", "gain"],
        "evidence": ["accuracy", "achieves", "reaches", "outperforming", "points", "gain", "reach"],
    },
    "limitation": {
        "triggers": ["limitation", "limit", "drawback", "weakness"],
        "evidence": ["limitation", "limited", "restricted", "only", "sensitive", "expensive", "weaker", "depends"],
    },
    "cost": {
        "triggers": ["cost", "energy", "consumption", "compute", "latency", "carbon", "expensive"],
        "evidence": ["cost", "energy", "gpu", "compute", "kwh", "latency", "hours", "carbon"],
    },
    "robustness": {
        "triggers": ["robust", "robustness", "corruption", "shift"],
        "evidence": ["robust", "robustness", "corruption", "corruptions", "shift", "noise", "blur"],
    },
    "comparison": {
        "triggers": ["compare", "comparison", "versus", "vs", "differ", "better"],
        "evidence": ["compared", "against", "versus", "baseline", "while", "than", "between"],
    },
}
_FACET_TRIGGER_STEMS = {f: {stem(w) for w in d["triggers"]} for f, d in FACETS.items()}
_FACET_EVIDENCE_STEMS = {f: {stem(t) for tok in d["evidence"] for t in tokenize(tok)} | {stem(w) for w in d["evidence"]}
                         for f, d in FACETS.items()}


@dataclass
class QueryInfo:
    original: str
    language: str
    translated: str
    terms: list[str] = field(default_factory=list)       # termes stemmés dédupliqués (sans mots génériques)
    unmapped: list[str] = field(default_factory=list)    # tokens FR non traduits (potentiel bruit)


def analyze_query(query: str) -> QueryInfo:
    lang = detect_language(query)
    if lang == "fr":      # inversion sujet-verbe : « aide-t-il » -> « aide »
        query = re.sub(r"-t-(?:il|elle|on|ils|elles)\b|-(?:il|elle|on|ils|elles|nous|vous)\b", "", query, flags=re.I)
    toks = [t for t in tokenize(query)]
    translated_tokens: list[str] = []
    unmapped: list[str] = []
    consumed = {p for t in toks if "-" in t and t in FR_EN and lang == "fr" for p in t.split("-")}
    for t in toks:
        if t in STOPWORDS or (t in consumed and t not in FR_EN):
            continue
        if lang == "fr" and t in FR_EN:
            translated_tokens.extend(tokenize(FR_EN[t]))
        else:
            translated_tokens.append(t)
            if lang == "fr" and not any(ch.isdigit() for ch in t) and "-" not in t:
                unmapped.append(stem(t))
    translated = " ".join(translated_tokens)
    # un composé à tiret (resnet-lite) ne doit pas compter 3 fois : on retire ses parties des termes de couverture
    parts = {stem(p) for t in translated_tokens if "-" in t for p in t.split("-") if len(p) >= 3 and not p.isdigit()}
    terms = [stem(t) for t in translated_tokens if t not in STOPWORDS and not ("-" not in t and stem(t) in parts)]
    terms = [t for t in unique(terms) if t not in GENERIC_QUERY_WORDS]
    return QueryInfo(query, lang, translated, terms, unique(unmapped))


def detect_facets(query: str) -> list[str]:
    info = analyze_query(query)
    stems = set(info.terms) | {stem(t) for t in tokenize(info.translated)}
    return [f for f, trig in _FACET_TRIGGER_STEMS.items() if stems & trig]


def facet_keywords(facet: str) -> list[str]:
    return list(FACETS.get(facet, {}).get("evidence", []))


def text_covers_facet(text: str, facet: str) -> bool:
    terms = set(content_terms(text))
    return bool(terms & _FACET_EVIDENCE_STEMS.get(facet, set()))
