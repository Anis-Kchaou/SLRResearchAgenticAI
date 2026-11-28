"""Accès HTTP minimal, borné (timeout, taille) et protégé contre le SSRF."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from .security import assert_public_http_url

USER_AGENT = "SLRResearchAI/0.1 (academic research tool)"


class NetworkError(RuntimeError):
    pass


def http_get(url: str, timeout: float = 15.0, max_bytes: int = 25 * 1024 * 1024) -> tuple[bytes, str]:
    assert_public_http_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:      # noqa: S310 (schéma validé)
            ctype = resp.headers.get("Content-Type", "")
            data = resp.read(max_bytes + 1)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise NetworkError(f"Échec HTTP pour {url}: {exc}") from exc
    if len(data) > max_bytes:
        raise NetworkError(f"Réponse trop volumineuse (> {max_bytes} octets) : {url}")
    return data, ctype


def http_get_json(url: str, timeout: float = 15.0) -> Any:
    data, _ = http_get(url, timeout=timeout, max_bytes=5 * 1024 * 1024)
    try:
        return json.loads(data.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise NetworkError(f"JSON invalide depuis {url}") from exc
