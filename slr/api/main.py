"""API FastAPI : uvicorn slr.api.main:app --reload"""
from __future__ import annotations

import json
import queue
import shutil
import tempfile
from threading import Thread
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..config import MODES, Settings
from ..service import SLRService

app = FastAPI(title="SLRResearchAI", version="0.1.0",
              description="Assistant agentique RAG pour la revue systématique de littérature")
_service: Optional[SLRService] = None


def get_service() -> SLRService:
    global _service
    if _service is None:
        _service = SLRService(Settings.from_env())
    return _service


def set_service(svc: SLRService) -> None:        # utilisé par les tests
    global _service
    _service = svc


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: str = "agentic_rerank"
    filters: Optional[dict] = None
    max_llm_calls: Optional[int] = Field(default=None, ge=1, le=200)
    max_searches: Optional[int] = Field(default=None, ge=1, le=100)


class ReviewRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=500)
    mode: str = "agentic_rerank"
    criteria: Optional[dict] = None


class RefRequest(BaseModel):
    ref: str = Field(min_length=3, max_length=500)


class EvalRequest(BaseModel):
    benchmark_path: str = "data/benchmark/benchmark.json"
    modes: Optional[list[str]] = None
    k: int = 5


def _check_mode(mode: str) -> None:
    if mode not in MODES:
        raise HTTPException(422, f"mode inconnu : {mode} (attendu : {', '.join(MODES)})")


def _stream_call(operation: Callable[[Callable[[dict[str, Any]], None]], dict[str, Any]]) -> StreamingResponse:
    events: queue.Queue[Optional[tuple[str, dict[str, Any]]]] = queue.Queue()

    def report_progress(event: dict[str, Any]) -> None:
        events.put(("progress", event))

    def run() -> None:
        try:
            events.put(("result", operation(report_progress)))
        except Exception as exc:
            events.put(("error", {"message": f"{type(exc).__name__}: {exc}"}))
        finally:
            events.put(None)

    Thread(target=run, daemon=True).start()

    def stream():
        while True:
            item = events.get()
            if item is None:
                return
            name, payload = item
            yield f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/stats")
def stats() -> dict:
    return get_service().stats()


@app.get("/papers")
def papers() -> list[dict]:
    return get_service().papers()


@app.get("/papers/{paper_id}")
def paper(paper_id: str) -> dict:
    d = get_service().paper_detail(paper_id)
    if d is None:
        raise HTTPException(404, "article introuvable")
    return d


@app.post("/compare")
def compare(paper_ids: list[str]) -> list[dict]:
    return get_service().compare(paper_ids)


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...), bib: Optional[UploadFile] = File(None),
                 csv_file: Optional[UploadFile] = File(None)) -> dict:
    svc = get_service()
    with tempfile.TemporaryDirectory() as tmp:
        saved = []
        for up in files:
            name = Path(up.filename or "upload").name            # jamais de chemin fourni par le client
            dest = Path(tmp) / name
            with open(dest, "wb") as fh:
                shutil.copyfileobj(up.file, fh, length=1024 * 1024)
            saved.append(str(dest))
        extra = {}
        for key, up in (("bib", bib), ("csv_path", csv_file)):
            if up is not None:
                dest = Path(tmp) / Path(up.filename or key).name
                with open(dest, "wb") as fh:
                    shutil.copyfileobj(up.file, fh)
                extra[key] = str(dest)
        return svc.ingest_paths(saved, **extra)


@app.post("/ingest/ref")
def ingest_ref(req: RefRequest) -> dict:
    return get_service().ingest_ref(req.ref)


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    _check_mode(req.mode)
    return get_service().ask(req.question, req.mode, req.filters, req.max_llm_calls, req.max_searches)


@app.post("/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    _check_mode(req.mode)
    return _stream_call(lambda callback: get_service().ask(
        req.question,
        req.mode,
        req.filters,
        req.max_llm_calls,
        req.max_searches,
        progress_callback=callback,
    ))


@app.post("/review")
def review(req: ReviewRequest) -> dict:
    _check_mode(req.mode)
    return get_service().review(req.topic, req.mode, req.criteria)


@app.post("/review/stream")
def review_stream(req: ReviewRequest) -> StreamingResponse:
    _check_mode(req.mode)
    return _stream_call(lambda callback: get_service().review(
        req.topic,
        req.mode,
        req.criteria,
        progress_callback=callback,
    ))


@app.get("/runs")
def runs(limit: int = 50) -> list[dict]:
    return get_service().runs(limit)


@app.post("/evaluate")
def evaluate(req: EvalRequest) -> dict:
    res = get_service().evaluate(req.benchmark_path, req.modes, req.k)
    return {"summary": res["summary"], "markdown": res["markdown"], "n_questions": res["n_questions"]}
