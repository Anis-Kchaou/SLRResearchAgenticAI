"""Passerelle LLM.

* `offline` : aucun appel réseau. Les agents utilisent leurs heuristiques déterministes
  (« fallback »). Les appels sont tout de même *comptés* (appels virtuels + tokens estimés)
  pour que la comparaison de coûts entre modes RAG reste significative.
* `anthropic` / `openai` / `ollama` : appels réels. En cas d'erreur ou de JSON invalide,
  on retombe sur le fallback heuristique (robustesse) ; le budget est toujours débité.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Optional, Protocol

from .config import Settings
from .orchestration.budget import Budget
from .text import approx_tokens


class Provider(Protocol):
    def complete(self, system: str, prompt: str, max_tokens: int = 1000) -> str: ...


class AnthropicProvider:
    def __init__(self, model: str, timeout: float = 30.0):
        import anthropic  # import paresseux : dépendance optionnelle

        self.client = anthropic.Anthropic(timeout=timeout)   # clé lue dans ANTHROPIC_API_KEY
        self.model = model

    def complete(self, system: str, prompt: str, max_tokens: int = 1000) -> str:
        msg = self.client.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                          messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


class OpenAIProvider:
    def __init__(self, model: str, timeout: float = 30.0):
        from openai import OpenAI

        self.client = OpenAI(timeout=timeout)                # clé lue dans OPENAI_API_KEY
        self.model = model

    def complete(self, system: str, prompt: str, max_tokens: int = 1000) -> str:
        r = self.client.chat.completions.create(
            model=self.model, max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
        return r.choices[0].message.content or ""


class OllamaProvider:
    def __init__(self, model: str, base_url: str, timeout: float = 30.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _complete(self, system: str, prompt: str, max_tokens: int, json_mode: bool) -> str:
        from urllib.request import Request, urlopen

        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        if json_mode:
            body["format"] = "json"
        payload = json.dumps(body).encode("utf-8")
        request = Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
        try:
            content = result["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ValueError("Réponse Ollama invalide : message.content manquant") from exc
        if not isinstance(content, str):
            raise ValueError("Réponse Ollama invalide : message.content doit être du texte")
        return content

    def complete(self, system: str, prompt: str, max_tokens: int = 1000) -> str:
        return self._complete(system, prompt, max_tokens, json_mode=False)

    def complete_json(self, system: str, prompt: str, max_tokens: int = 1000) -> str:
        return self._complete(system, prompt, max_tokens, json_mode=True)


def make_provider(settings: Settings) -> Optional[Provider]:
    name = settings.llm_provider.lower()
    if name == "anthropic":
        return AnthropicProvider(settings.llm_model, settings.llm_timeout_s)
    if name == "openai":
        return OpenAIProvider(settings.llm_model, settings.llm_timeout_s)
    if name == "ollama":
        return OllamaProvider(
            settings.llm_model, settings.ollama_base_url, settings.llm_timeout_s
        )
    return None


_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json_loose(text: str) -> Any:
    """Extrait un JSON d'une réponse LLM (gère les blocs ```json et le texte autour)."""
    m = _JSON_RE.search(text)
    if m:
        text = m.group(1)
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for open_c, close_c in (("{", "}"), ("[", "]")):
            i, j = text.find(open_c), text.rfind(close_c)
            if i != -1 and j > i:
                try:
                    return json.loads(text[i:j + 1])
                except json.JSONDecodeError:
                    continue
    raise ValueError("JSON invalide")


class LLMGateway:
    def __init__(self, provider: Optional[Provider] = None, budget: Optional[Budget] = None,
                 progress_callback: Optional[Callable[[dict[str, Any]], None]] = None):
        self.provider = provider
        self.budget = budget or Budget()
        self.errors: list[str] = []
        self.progress_callback = progress_callback

    @property
    def online(self) -> bool:
        return self.provider is not None

    def _provider_name(self) -> str:
        if isinstance(self.provider, OllamaProvider):
            return f"Ollama · {self.provider.model}"
        if isinstance(self.provider, AnthropicProvider):
            return f"Anthropic · {self.provider.model}"
        if isinstance(self.provider, OpenAIProvider):
            return f"OpenAI · {self.provider.model}"
        return type(self.provider).__name__ if self.provider is not None else "Heuristique locale"

    def _emit(self, task: str, status: str, tool: str, message: str) -> None:
        if self.progress_callback is not None:
            self.progress_callback({
                "status": status,
                "node": task,
                "tool": tool,
                "message": message,
            })

    def _run(self, task: str, system: str, prompt: str, fallback: Callable[[], Any], parse: bool) -> Any:
        self.budget.charge_call(task)          # peut lever BudgetExceeded
        t0 = time.perf_counter()
        result: Any = None
        raw = ""
        if self.provider is not None:
            tool = self._provider_name()
            self._emit(task, "tool_started", tool, f"Appel de {tool} pour l'étape « {task} ».")
            try:
                if parse and isinstance(self.provider, OllamaProvider):
                    raw = self.provider.complete_json(system, prompt)
                else:
                    raw = self.provider.complete(system, prompt)
                result = parse_json_loose(raw) if parse else raw
                if result is None:
                    raise ValueError("Le fournisseur a renvoyé une réponse vide")
            except Exception as exc:           # timeouts, erreurs API, JSON invalide…
                self.errors.append(f"{task}: {type(exc).__name__}: {exc}")
                self._emit(
                    task,
                    "tool_failed",
                    tool,
                    f"{tool} a échoué ({type(exc).__name__}: {exc}) ; fallback heuristique utilisé.",
                )
                result = None
        if self.provider is None:
            tool = self._provider_name()
            self._emit(task, "tool_started", tool, f"Étape « {task} » exécutée par heuristiques locales.")
            result = fallback()
            raw = raw or (json.dumps(result, ensure_ascii=False, default=str) if parse else str(result))
            self._emit(task, "tool_completed", tool, f"Heuristiques locales terminées pour « {task} ».")
        elif result is None:
            result = fallback()
            raw = raw or (json.dumps(result, ensure_ascii=False, default=str) if parse else str(result))
        else:
            elapsed = time.perf_counter() - t0
            result_kind = "JSON valide" if parse else "réponse reçue"
            self._emit(
                task,
                "tool_completed",
                self._provider_name(),
                f"{self._provider_name()} a terminé « {task} » ({result_kind}, {elapsed:.1f} s).",
            )
        self.budget.add_tokens(approx_tokens(system) + approx_tokens(prompt) + approx_tokens(raw))
        self.budget.latency_s += time.perf_counter() - t0
        return result

    def ask_text(self, task: str, system: str, prompt: str, fallback: Callable[[], str]) -> str:
        return self._run(task, system, prompt, fallback, parse=False)

    def ask_json(self, task: str, system: str, prompt: str, fallback: Callable[[], Any]) -> Any:
        return self._run(task, system, prompt, fallback, parse=True)


def make_gateway(settings: Settings, budget: Optional[Budget] = None,
                 progress_callback: Optional[Callable[[dict[str, Any]], None]] = None) -> LLMGateway:
    budget = budget or Budget(settings.max_llm_calls, settings.max_searches, settings.max_tokens)
    return LLMGateway(make_provider(settings), budget, progress_callback)
