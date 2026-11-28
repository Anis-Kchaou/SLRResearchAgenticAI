"""Budget agentique : plafonne appels LLM, recherches et tokens (et sert à mesurer le coût)."""
from __future__ import annotations

from dataclasses import dataclass, field


class BudgetExceeded(RuntimeError):
    """Levée quand une ressource du budget est épuisée."""


@dataclass
class Budget:
    max_llm_calls: int = 40
    max_searches: int = 16
    max_tokens: int = 80000
    llm_calls: int = 0
    searches: int = 0
    tokens: int = 0
    latency_s: float = 0.0
    calls_by_task: dict[str, int] = field(default_factory=dict)

    def can_call(self, n: int = 1) -> bool:
        return self.llm_calls + n <= self.max_llm_calls and self.tokens < self.max_tokens

    def can_search(self, n: int = 1) -> bool:
        return self.searches + n <= self.max_searches

    def charge_call(self, task: str = "llm") -> None:
        if not self.can_call():
            raise BudgetExceeded(f"budget LLM épuisé ({self.llm_calls}/{self.max_llm_calls} appels, {self.tokens} tokens)")
        self.llm_calls += 1
        self.calls_by_task[task] = self.calls_by_task.get(task, 0) + 1

    def charge_search(self) -> None:
        if not self.can_search():
            raise BudgetExceeded(f"budget de recherches épuisé ({self.searches}/{self.max_searches})")
        self.searches += 1

    def add_tokens(self, n: int) -> None:
        self.tokens += n

    def snapshot(self) -> dict:
        return {"llm_calls": self.llm_calls, "searches": self.searches, "tokens": self.tokens,
                "latency_s": round(self.latency_s, 4), "calls_by_task": dict(self.calls_by_task),
                "limits": {"max_llm_calls": self.max_llm_calls, "max_searches": self.max_searches,
                           "max_tokens": self.max_tokens}}
