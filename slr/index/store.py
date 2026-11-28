"""Persistance SQLite : papiers, chunks, décisions de screening, historique des exécutions."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from ..models import Chunk, Paper

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (paper_id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (chunk_id TEXT PRIMARY KEY, paper_id TEXT NOT NULL, page INTEGER, data TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_chunks_paper ON chunks(paper_id);
CREATE TABLE IF NOT EXISTS screening (paper_id TEXT, decision TEXT, reason TEXT, stage TEXT, run_id INTEGER);
CREATE TABLE IF NOT EXISTS runs (run_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at REAL, mode TEXT,
    question TEXT, abstained INTEGER, report_md TEXT, metrics TEXT);
"""


class SQLiteStore:
    def __init__(self, path: str = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # --- papers / chunks
    def upsert_paper(self, paper: Paper) -> None:
        with self._lock:
            self.conn.execute("INSERT OR REPLACE INTO papers VALUES (?, ?)",
                              (paper.paper_id, json.dumps(paper.to_dict(), ensure_ascii=False)))
            self.conn.commit()

    def add_chunks(self, chunks: list[Chunk]) -> None:
        with self._lock:
            self.conn.executemany(
                "INSERT OR REPLACE INTO chunks VALUES (?, ?, ?, ?)",
                [(c.chunk_id, c.paper_id, c.page, json.dumps(c.to_dict(), ensure_ascii=False)) for c in chunks])
            self.conn.commit()

    def all_papers(self) -> list[Paper]:
        with self._lock:
            rows = self.conn.execute("SELECT data FROM papers ORDER BY paper_id").fetchall()
        return [Paper.from_dict(json.loads(r[0])) for r in rows]

    def all_chunks(self) -> list[Chunk]:
        with self._lock:
            rows = self.conn.execute("SELECT data FROM chunks ORDER BY paper_id, page, chunk_id").fetchall()
        return [Chunk.from_dict(json.loads(r[0])) for r in rows]

    def delete_paper(self, paper_id: str) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM chunks WHERE paper_id=?", (paper_id,))
            self.conn.execute("DELETE FROM papers WHERE paper_id=?", (paper_id,))
            self.conn.commit()

    # --- screening
    def save_screening(self, decisions: list[dict], run_id: Optional[int] = None) -> None:
        with self._lock:
            self.conn.executemany("INSERT INTO screening VALUES (?, ?, ?, ?, ?)",
                                  [(d["paper_id"], d["decision"], d.get("reason", ""), d.get("stage", ""), run_id)
                                   for d in decisions])
            self.conn.commit()

    # --- runs
    def log_run(self, mode: str, question: str, abstained: bool, report_md: str, metrics: dict[str, Any]) -> int:
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO runs (created_at, mode, question, abstained, report_md, metrics) VALUES (?, ?, ?, ?, ?, ?)",
                (time.time(), mode, question, int(abstained), report_md, json.dumps(metrics, default=str)))
            self.conn.commit()
            return int(cur.lastrowid)

    def list_runs(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT run_id, created_at, mode, question, abstained, metrics FROM runs ORDER BY run_id DESC LIMIT ?",
                (limit,)).fetchall()
        return [{"run_id": r[0], "created_at": r[1], "mode": r[2], "question": r[3],
                 "abstained": bool(r[4]), "metrics": json.loads(r[5] or "{}")} for r in rows]

    def get_run(self, run_id: int) -> Optional[dict]:
        with self._lock:
            r = self.conn.execute("SELECT run_id, mode, question, abstained, report_md, metrics FROM runs WHERE run_id=?",
                                  (run_id,)).fetchone()
        return None if not r else {"run_id": r[0], "mode": r[1], "question": r[2], "abstained": bool(r[3]),
                                   "report_md": r[4], "metrics": json.loads(r[5] or "{}")}
