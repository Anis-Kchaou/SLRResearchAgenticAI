"""Vérificateur de preuves (Evidence/Critic) : ancrage de chaque affirmation dans les chunks cités.

Contrôles déterministes (indépendants du LLM, donc reproductibles) :
  1. la citation désigne un chunk qui existe ;
  2. la page citée correspond à la page du chunk ;
  3. tous les nombres de l'affirmation apparaissent dans les chunks cités ;
  4. la couverture lexicale de l'affirmation par les chunks cités dépasse un seuil ;
  5. toute affirmation chiffrée sans citation est rejetée.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..index.hybrid_index import HybridIndex
from ..models import ABSTAIN_EN, ABSTAIN_FR, Answer, Claim
from ..text import content_terms, fold

CITE_RE = re.compile(r"\[([^\[\]]+?),\s*page\s+(\d+),\s*chunk\s+([A-Za-z0-9_.\-]+)\]")
NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
_STRIP = " \t-•*:;,"


def parse_claims(text: str) -> list[Claim]:
    claims: list[Claim] = []
    for line in text.splitlines():
        line_s = line.strip()
        if not line_s or line_s.startswith("#") or line_s in (ABSTAIN_FR, ABSTAIN_EN):
            continue
        pos, line_claims = 0, []
        for m in CITE_RE.finditer(line):
            seg = line[pos:m.start()].strip(_STRIP).strip(" .")
            cit = (m.group(1).strip(), int(m.group(2)), m.group(3))
            if not seg and line_claims:
                line_claims[-1].citations.append(cit)
            else:
                line_claims.append(Claim(seg, [cit]))
            pos = m.end()
        tail = line[pos:].strip(_STRIP).strip(" .")
        if tail and (not line_claims) and NUM_RE.search(tail) and len(tail.split()) >= 4:
            line_claims.append(Claim(tail, []))
        elif tail and line_claims and len(tail.split()) >= 4 and NUM_RE.search(tail):
            line_claims.append(Claim(tail, []))
        claims.extend(line_claims)
    return claims


@dataclass
class VerificationResult:
    claims: list[Claim] = field(default_factory=list)
    citations_total: int = 0
    citations_valid: int = 0

    @property
    def grounded_ratio(self) -> float:
        return sum(1 for c in self.claims if c.supported) / len(self.claims) if self.claims else 0.0

    @property
    def hallucination_rate(self) -> float:
        return sum(1 for c in self.claims if not c.supported) / len(self.claims) if self.claims else 0.0

    @property
    def citation_accuracy(self) -> float:
        return self.citations_valid / self.citations_total if self.citations_total else 0.0

    @property
    def faithfulness(self) -> float:
        return sum(c.support_score for c in self.claims) / len(self.claims) if self.claims else 0.0

    def to_dict(self) -> dict:
        return {"claims": [c.to_dict() for c in self.claims], "grounded_ratio": round(self.grounded_ratio, 4),
                "hallucination_rate": round(self.hallucination_rate, 4),
                "citation_accuracy": round(self.citation_accuracy, 4), "faithfulness": round(self.faithfulness, 4),
                "citations_total": self.citations_total, "citations_valid": self.citations_valid}


class EvidenceVerifier:
    def __init__(self, index: HybridIndex, threshold: float = 0.6):
        self.index, self.threshold = index, threshold

    def verify_text(self, text: str) -> VerificationResult:
        res = VerificationResult(claims=parse_claims(text))
        for claim in res.claims:
            self._check(claim, res)
        return res

    def verify_answer(self, answer: Answer) -> VerificationResult:
        if answer.abstained:
            return VerificationResult()
        res = self.verify_text(answer.text)
        answer.claims = res.claims
        return res

    def _check(self, claim: Claim, res: VerificationResult) -> None:
        if not claim.citations:
            claim.supported, claim.support_score = False, 0.0
            claim.issues.append("affirmation chiffrée sans citation")
            return
        valid_chunks = []
        for label, page, cid in claim.citations:
            res.citations_total += 1
            chunk = self.index.get_chunk(cid)
            if chunk is None:
                claim.issues.append(f"chunk inexistant : {cid}")
            elif chunk.page != page:
                claim.issues.append(f"page incorrecte pour {cid} (citée {page}, réelle {chunk.page})")
            else:
                res.citations_valid += 1
                valid_chunks.append(chunk)
        if not valid_chunks:
            claim.supported, claim.support_score = False, 0.0
            return
        corpus = " ".join(c.text for c in valid_chunks)
        corpus_terms = set(content_terms(corpus))
        claim_terms = [t for t in content_terms(claim.text)]
        norm_claim = re.sub(r"\W+", " ", fold(claim.text)).strip()
        norm_corpus = re.sub(r"\W+", " ", fold(corpus)).strip()
        if norm_claim and norm_claim in norm_corpus:
            score = 1.0
        else:
            score = (sum(t in corpus_terms for t in claim_terms) / len(claim_terms)) if claim_terms else 0.0
        claim.support_score = round(score, 4)
        corpus_nums = set(NUM_RE.findall(corpus))
        missing = [n for n in NUM_RE.findall(claim.text) if n not in corpus_nums]
        if missing:
            claim.issues.append(f"nombre(s) absent(s) du chunk cité : {', '.join(missing)}")
        claim.supported = (score >= self.threshold) and not missing and len(valid_chunks) == len(claim.citations)
        if score < self.threshold:
            claim.issues.append(f"couverture lexicale insuffisante ({score:.2f})")
