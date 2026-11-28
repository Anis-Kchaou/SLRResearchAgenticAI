"""Modèles de données sérialisables en JSON."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


def _from_dict(cls, d: dict):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class Paper:
    paper_id: str
    title: str
    authors: list[str] = field(default_factory=list)
    year: Optional[int] = None
    doi: Optional[str] = None
    abstract: str = ""
    source: str = "local"
    study_type: str = ""
    domain: str = ""
    url: str = ""
    quality: Optional[float] = None
    path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Paper":
        return _from_dict(cls, d)


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    title: str
    text: str
    page: int = 1
    section: str = ""
    authors: list[str] = field(default_factory=list)
    year: Optional[int] = None
    doi: Optional[str] = None
    source: str = "local"
    study_type: str = ""
    domain: str = ""
    quality: Optional[float] = None

    def index_text(self) -> str:
        """Texte contextualisé (titre + section + corps) utilisé pour BM25 et embeddings."""
        head = f"{self.title}. {self.section}. " if self.section else f"{self.title}. "
        return head + self.text

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return _from_dict(cls, d)


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    components: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"chunk": self.chunk.to_dict(), "score": round(self.score, 5),
                "components": {k: round(v, 5) for k, v in self.components.items()}}


class ResearchQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    rq_id: str = Field(pattern=r"^RQ\.[1-9]\d*$")
    text: str = Field(min_length=1)
    facets: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


@dataclass
class Evidence:
    chunk_id: str
    paper_id: str
    page: int
    quote: str
    facet: str = "general"
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Claim:
    text: str
    citations: list[tuple[str, int, str]] = field(default_factory=list)   # (label, page, chunk_id)
    supported: Optional[bool] = None
    support_score: float = 0.0
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["citations"] = [list(c) for c in self.citations]
        return d


@dataclass
class Answer:
    rq_id: str
    text: str
    language: str = "en"
    abstained: bool = False
    claims: list[Claim] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"rq_id": self.rq_id, "text": self.text, "language": self.language,
                "abstained": self.abstained, "claims": [c.to_dict() for c in self.claims]}


ABSTAIN_FR = "Information insuffisante dans le corpus. Je ne peux pas fournir une réponse fiable."
ABSTAIN_EN = "Insufficient information in the corpus. I cannot provide a reliable answer."


def abstain_message(language: str) -> str:
    return ABSTAIN_FR if language == "fr" else ABSTAIN_EN
