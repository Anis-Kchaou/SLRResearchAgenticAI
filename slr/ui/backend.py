"""Backend de l'UI : appelle FastAPI si SLR_API_URL est défini, sinon le service en local."""
from __future__ import annotations

import os
import json
from typing import Any, Callable, Optional

from ..config import Settings
from ..service import SLRService


class RemoteBackend:
    def __init__(self, base_url: str):
        import requests

        self.base, self.http = base_url.rstrip("/"), requests

    def _get(self, path: str):
        r = self.http.get(self.base + path, timeout=120)
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, **kw):
        r = self.http.post(self.base + path, timeout=300, **kw)
        r.raise_for_status()
        return r.json()

    def _post_stream(self, path: str, progress_callback: Callable[[dict[str, Any]], None], **kw):
        result = None
        with self.http.post(self.base + path, timeout=(10, 300), stream=True, **kw) as response:
            response.raise_for_status()
            event_name = ""
            for line in response.iter_lines(decode_unicode=True):
                if isinstance(line, bytes):
                    line = line.decode("utf-8")
                if not line:
                    event_name = ""
                    continue
                if line.startswith("event:"):
                    event_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    payload = json.loads(line.split(":", 1)[1].strip())
                    if event_name == "progress":
                        progress_callback(payload)
                    elif event_name == "result":
                        result = payload
                    elif event_name == "error":
                        raise RuntimeError(payload.get("message", "Erreur pendant la recherche distante"))
        if result is None:
            raise RuntimeError("Le flux de progression s'est terminé sans résultat.")
        return result

    def stats(self): return self._get("/stats")
    def papers(self): return self._get("/papers")
    def paper_detail(self, pid): return self._get(f"/papers/{pid}")
    def compare(self, ids): return self._post("/compare", json=ids)
    def runs(self, limit=50): return self._get(f"/runs?limit={limit}")
    def ask(self, question, mode="agentic_rerank", filters=None,
            progress_callback: Optional[Callable[[dict[str, Any]], None]] = None, **kw):
        payload = {"question": question, "mode": mode, "filters": filters}
        payload.update({key: kw[key] for key in ("max_llm_calls", "max_searches") if kw.get(key) is not None})
        if progress_callback is not None:
            return self._post_stream("/ask/stream", progress_callback, json=payload)
        return self._post("/ask", json=payload)
    def review(self, topic, mode="agentic_rerank", criteria=None,
               progress_callback: Optional[Callable[[dict[str, Any]], None]] = None):
        payload = {"topic": topic, "mode": mode, "criteria": criteria}
        if progress_callback is not None:
            return self._post_stream("/review/stream", progress_callback, json=payload)
        return self._post("/review", json=payload)
    def ingest_ref(self, ref): return self._post("/ingest/ref", json={"ref": ref})
    def ingest_uploads(self, files: list[tuple[str, bytes]]):
        return self._post("/ingest", files=[("files", (n, b)) for n, b in files])
    def evaluate(self, benchmark_path, modes=None, k=5):
        return self._post("/evaluate", json={"benchmark_path": benchmark_path, "modes": modes, "k": k})
    def load_sample_corpus(self): raise RuntimeError("Chargez le corpus d'exemple via le CLI côté serveur.")


class LocalBackend(SLRService):
    def ingest_uploads(self, files: list[tuple[str, bytes]]):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, data in files:
                p = Path(tmp) / Path(name).name
                p.write_bytes(data)
                paths.append(str(p))
            return self.ingest_paths(paths)


_backend: Optional[object] = None


def get_backend():
    global _backend
    if _backend is None:
        url = os.getenv("SLR_API_URL")
        _backend = RemoteBackend(url) if url else LocalBackend(Settings.from_env())
    return _backend
