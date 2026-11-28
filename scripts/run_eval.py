"""Évaluation comparative des 4 modes RAG : python scripts/run_eval.py [--benchmark ...] [--out results]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slr.config import MODES, Settings                      # noqa: E402
from slr.evaluation.runner import run_benchmark             # noqa: E402
from slr.service import SLRService                          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--benchmark", default="data/benchmark/benchmark.json")
ap.add_argument("--corpus", default="data/sample_corpus")
ap.add_argument("--out", default="results")
ap.add_argument("-k", type=int, default=5)
a = ap.parse_args()

svc = SLRService(Settings.from_env().with_(db_path=":memory:"))
print(svc.load_sample_corpus(a.corpus)["papers_added"], "articles indexés")
res = run_benchmark(svc, a.benchmark, list(MODES), a.k, out_dir=a.out)
print(res["markdown"])
