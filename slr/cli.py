"""CLI : python -m slr.cli <commande>   (ingest | ask | review | eval | stats | papers)"""
from __future__ import annotations

import argparse
import json
import sys

from .config import MODES, Settings
from .service import SLRService


def _show_progress(event: dict) -> None:
    if event["status"] in ("started", "progress"):
        print(f"[{event['node']}] {event['message']}", file=sys.stderr, flush=True)
    elif event["status"] in ("tool_started", "tool_completed", "tool_failed"):
        state = {
            "tool_started": "DÉMARRAGE",
            "tool_completed": "TERMINÉ",
            "tool_failed": "ÉCHEC",
        }[event["status"]]
        print(
            f"  [outil · {event.get('tool', event['node'])} · {state}] {event['message']}",
            file=sys.stderr,
            flush=True,
        )


def _show_warnings(result: dict) -> None:
    for warning in result.get("warnings", []):
        print(f"AVERTISSEMENT : {warning}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="slr", description="SLRResearchAI — revue systématique agentique (RAG)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="importer PDF/TXT, BibTeX, CSV, DOI ou URL")
    p.add_argument("paths", nargs="*", help="fichiers ou dossiers")
    p.add_argument("--bib"), p.add_argument("--csv"), p.add_argument("--ref", action="append", default=[], help="DOI ou URL")
    p.add_argument("--sample", action="store_true", help="charger le corpus synthétique de démonstration")

    p = sub.add_parser("ask", help="poser une question")
    p.add_argument("question"), p.add_argument("--mode", default="agentic_rerank", choices=MODES)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("review", help="revue systématique à partir d'un sujet")
    p.add_argument("topic"), p.add_argument("--mode", default="agentic_rerank", choices=MODES)

    p = sub.add_parser("eval", help="comparer les 4 modes RAG sur le benchmark")
    p.add_argument("--benchmark", default="data/benchmark/benchmark.json"), p.add_argument("--out", default="results")
    p.add_argument("-k", type=int, default=5)

    sub.add_parser("stats"), sub.add_parser("papers")
    args = ap.parse_args(argv)

    svc = SLRService(Settings.from_env())
    if args.cmd == "ingest":
        from pathlib import Path
        total = {"papers_added": 0, "chunks_added": 0, "skipped": [], "security_alerts": []}
        reps = []
        if args.sample:
            reps.append(svc.load_sample_corpus())
        for path in args.paths:
            pp = Path(path)
            reps.append(svc.ingest_directory(path, args.bib, args.csv) if pp.is_dir() else svc.ingest_paths([path], args.bib, args.csv))
        for ref in args.ref:
            reps.append(svc.ingest_ref(ref))
        for r in reps:
            total["papers_added"] += r["papers_added"]
            total["chunks_added"] += r["chunks_added"]
            total["skipped"] += r["skipped"]
            total["security_alerts"] += r["security_alerts"]
        print(json.dumps(total, indent=2, ensure_ascii=False))
    elif args.cmd == "ask":
        r = svc.ask(args.question, args.mode, progress_callback=_show_progress)
        _show_warnings(r)
        print(json.dumps(r, indent=2, ensure_ascii=False, default=str) if args.json else r["markdown"])
    elif args.cmd == "review":
        r = svc.review(args.topic, args.mode, progress_callback=_show_progress)
        _show_warnings(r)
        print(r["markdown"])
    elif args.cmd == "eval":
        from .evaluation.runner import run_benchmark
        res = run_benchmark(svc, args.benchmark, list(MODES), args.k, out_dir=args.out)
        print(res["markdown"])
        print(f"Résultats écrits dans {args.out}/")
    elif args.cmd == "stats":
        print(json.dumps(svc.stats(), indent=2, ensure_ascii=False))
    elif args.cmd == "papers":
        for p in svc.papers():
            print(f"{p['paper_id']:<12} {p['year'] or '----'}  {p['n_chunks']:>3} chunks  {p['title']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
