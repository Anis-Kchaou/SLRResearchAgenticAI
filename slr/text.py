"""Utilitaires texte partagés : normalisation, tokenisation, stemming léger, phrases.

Tout le pipeline (BM25, embeddings de repli, graders, vérificateur) s'appuie sur
ces fonctions afin que "ce qui est indexé" et "ce qui est comparé" soient cohérents.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

EN_STOP = set(
    """a an the of in on at to for from by with without and or but if then than that this these
    those is are was were be been being do does did done has have had it its as into over under
    about which what who whom whose how why when where can could should would may might will
    shall not no nor so such also more most less least very per via vs versus between among
    within each other any all both few many much some""".split()
)
FR_STOP = set(
    """le la les un une des du de d l au aux et ou mais si alors que qui quoi quel quelle quels
    quelles ce cet cette ces est sont etait etre ete ont avait avoir il elle ils elles on nous
    vous je tu en dans sur sous par pour avec sans entre chez plus moins tres aussi comme ne pas
    n y se s qu t c j m ni donc car lorsque quand comment pourquoi dont leur leurs son sa ses
    mon ma mes ton ta tes notre nos votre vos peu fait font faire""".split()
)
STOPWORDS = EN_STOP | FR_STOP

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])")


def fold(s: str) -> str:
    """Minuscule + suppression des accents (coût -> cout)."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.lower().replace("’", "'").replace("œ", "oe")


def tokenize(text: str) -> list[str]:
    """Tokens repliés. Les composés à tiret émettent le composé ET ses parties
    (imagenet-100 -> imagenet-100, imagenet ; self-supervised -> self-supervised, self, supervised)."""
    text = fold(text).replace("'", " ")
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text):
        out.append(tok)
        if "-" in tok:
            for part in tok.split("-"):
                if len(part) >= 3 and not part.isdigit():
                    out.append(part)
    return out


_SUFFIXES = ("ations", "ation", "ements", "ement", "ments", "ment", "ingly", "ings", "ing",
             "edly", "ed", "ers", "er", "ness", "ies", "es", "s", "ly")


def stem(tok: str) -> str:
    """Stemmer volontairement simple (suffixes EN/FR courants). Pas de dépendance externe."""
    if len(tok) <= 3 or not tok.isalpha():
        return tok
    for suf in _SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            if suf == "s" and tok.endswith(("ss", "us", "is")):
                continue
            tok = tok[: -len(suf)] + ("y" if suf == "ies" else "")
            break
    if tok.endswith("e") and len(tok) > 4:
        tok = tok[:-1]
    return tok


def content_terms(text: str) -> list[str]:
    """Tokens non vides, stemmés (avec répétitions : utile pour tf)."""
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS]


def unique(seq: Iterable[str]) -> list[str]:
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_RE.split(text.strip()) if p.strip()]
    return parts


def word_count(text: str) -> int:
    return len(text.split())


def approx_tokens(text: str) -> int:
    """Estimation grossière du nombre de tokens LLM (1 mot ~ 1.3 token)."""
    return int(len(text.split()) * 1.3) + 1


_FR_MARK = {"le", "la", "les", "des", "du", "est", "sont", "quel", "quelle", "quels", "quelles",
            "pour", "dans", "avec", "sur", "et", "comment", "qui", "une", "un", "au", "aux", "d", "l",
            "peu", "que", "ce", "cette"}
_EN_MARK = {"the", "of", "is", "are", "what", "which", "how", "does", "do", "with", "for", "and",
            "in", "on", "to", "a", "that", "this"}


def detect_language(text: str) -> str:
    """Détection FR/EN basée sur des mots-outils (suffisant pour router la glossaire/les gabarits)."""
    toks = fold(text).replace("'", " ").split()
    toks = [re.sub(r"[^a-z]", "", t) for t in toks]
    fr = sum(t in _FR_MARK for t in toks)
    en = sum(t in _EN_MARK for t in toks)
    if re.search(r"[àâçéèêëîïôûùüÿœ]", text.lower()):
        fr += 1
    return "fr" if fr > en else "en"
