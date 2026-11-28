import json
import tempfile
import unittest
from pathlib import Path

from slr.evaluation.benchmark import load_benchmark
from slr.evaluation.metrics import (completeness, facet_coverage, mrr, ndcg_at_k, precision_at_k, recall_at_k,
                                    relevant_docs_found)
from slr.evaluation.runner import run_benchmark

from .helpers import BENCH, sample_service


class TestMetrics(unittest.TestCase):
    ranked = [("a", 1), ("b", 1), ("c", 2), ("d", 1)]
    rel = {("a", 1), ("c", 2), ("z", 9)}

    def test_precision_recall_mrr_ndcg(self):
        self.assertAlmostEqual(precision_at_k(self.ranked, self.rel, 4), 0.5)
        self.assertAlmostEqual(recall_at_k(self.ranked, self.rel, 4), 2 / 3)
        self.assertAlmostEqual(mrr(self.ranked, self.rel), 1.0)
        self.assertAlmostEqual(mrr([("x", 1), ("a", 1)], self.rel), 0.5)
        self.assertEqual(mrr([("x", 1)], self.rel), 0.0)
        self.assertEqual(ndcg_at_k([("a", 1), ("c", 2), ("z", 9)], self.rel, 3), 1.0)
        self.assertLess(ndcg_at_k([("x", 1), ("a", 1), ("c", 2)], self.rel, 3), 1.0)
        self.assertEqual(recall_at_k(self.ranked, set(), 3), 0.0)

    def test_doc_recall_facets_completeness(self):
        self.assertAlmostEqual(relevant_docs_found(self.ranked, self.rel, 2), 1 / 3)
        self.assertEqual(facet_coverage(["the training cost is high"], ["cost", "robustness"]), 0.5)
        self.assertEqual(facet_coverage([], []), 1.0)
        self.assertEqual(completeness("It reaches 92.1% on CIFAR-100", ["92.1", "cifar-100", "missing"]), 2 / 3)


class TestBenchmarkRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = sample_service()

    def test_benchmark_file_is_well_formed(self):
        items = load_benchmark(BENCH)
        self.assertGreaterEqual(len(items), 20)
        self.assertTrue({"fr", "en"} <= {i.language for i in items})
        self.assertTrue({"easy", "medium", "hard"} <= {i.difficulty for i in items})
        self.assertTrue(any(not i.answerable for i in items))
        self.assertTrue(all(i.relevant for i in items if i.answerable))
        for it in items:                                           # les pages "gold" existent dans le corpus
            for pid, page in it.relevant:
                self.assertTrue(any(c.paper_id == pid and c.page == page for c in self.svc.index.chunks.values()), (it.id, pid, page))

    def test_compare_four_rag_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = run_benchmark(self.svc, str(BENCH), ["fixed", "hybrid", "agentic", "agentic_rerank"], 5, out_dir=tmp)
            self.assertEqual(set(res["summary"]), {"fixed", "hybrid", "agentic", "agentic_rerank"})
            self.assertEqual(len(res["per_item"]), 4 * res["n_questions"])
            for name in ("eval_summary.json", "eval_report.md", "eval_per_item.csv"):
                self.assertTrue((Path(tmp) / name).exists(), name)
            json.loads((Path(tmp) / "eval_summary.json").read_text())
        s = res["summary"]
        self.assertEqual(s["agentic"]["correct_abstention_rate"], 1)
        self.assertGreaterEqual(s["agentic"]["correct_abstention_rate"], s["fixed"]["correct_abstention_rate"])
        self.assertGreater(s["agentic"]["avg_llm_calls"], s["fixed"]["avg_llm_calls"])       # l'agentique coûte plus cher
        self.assertGreater(s["agentic"]["avg_searches"], s["fixed"]["avg_searches"])
        self.assertGreaterEqual(s["hybrid"]["ndcg_at_k"], s["fixed"]["ndcg_at_k"])
        self.assertEqual(s["agentic_rerank"]["hallucination_rate"], 0.0)

    def test_evaluation_is_reproducible(self):
        strip = lambda d: {m: {k: v for k, v in s.items() if k != "avg_latency_s"} for m, s in d.items()}
        a = strip(run_benchmark(self.svc, str(BENCH), ["agentic_rerank"])["summary"])
        b = strip(run_benchmark(sample_service(), str(BENCH), ["agentic_rerank"])["summary"])
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
