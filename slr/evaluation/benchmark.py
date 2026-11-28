from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class BenchmarkItem:
    id: str
    question: str
    language: str = "en"
    difficulty: str = "medium"
    answerable: bool = True
    expected_answer: str = ""
    relevant: list[tuple[str, int]] = field(default_factory=list)      # (paper_id, page)
    facets: list[str] = field(default_factory=list)
    expected_keywords: list[str] = field(default_factory=list)


def load_benchmark(path: str | Path) -> list[BenchmarkItem]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = []
    for d in data["items"]:
        d = dict(d)
        d["relevant"] = [tuple(r) for r in d.get("relevant", [])]
        items.append(BenchmarkItem(**d))
    return items
