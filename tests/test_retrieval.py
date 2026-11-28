import unittest

from slr.index.hybrid_index import Filters
from slr.retrieval.fusion import minmax, rrf, weighted_fusion
from slr.retrieval.multiquery import expand_query, targeted_queries

from .helpers import sample_service


class TestFusion(unittest.TestCase):
    def test_weighted_fusion_formula_04_06(self):
        lex = [("a", 2.0), ("b", 1.0)]
        dense = [("a", 0.1), ("b", 0.9)]
        out = {cid: s for cid, s, _ in weighted_fusion(lex, dense, 0.4, 0.6)}
        self.assertAlmostEqual(out["a"], 0.4 * 1.0 + 0.6 * 0.0)
        self.assertAlmostEqual(out["b"], 0.4 * 0.0 + 0.6 * 1.0)
        self.assertEqual(weighted_fusion(lex, dense)[0][0], "b")

    def test_minmax_handles_constant_and_empty(self):
        self.assertEqual(minmax([]), {})
        self.assertEqual(minmax([("a", 3.0), ("b", 3.0)]), {"a": 1.0, "b": 1.0})

    def test_rrf_rewards_agreement(self):
        out = rrf([["a", "b", "c"], ["a", "c", "b"]], k=60)
        self.assertEqual(out[0][0], "a")
        self.assertGreater(out[1][1], out[2][1] - 1e-12)


class TestRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = sample_service()
        cls.r = cls.svc.retriever

    def test_lexical_finds_exact_term(self):
        top = self.r.retrieve("kWh", 3, "lexical")[0]
        self.assertEqual(top.chunk.paper_id, "paper_h")

    def test_semantic_returns_scored_chunks(self):
        res = self.r.retrieve("energy consumption of training", 5, "semantic")
        self.assertTrue(res and all(sc.score > 0 for sc in res))
        self.assertEqual(res[0].chunk.paper_id, "paper_h")

    def test_hybrid_exposes_both_components(self):
        res = self.r.retrieve("transformer training cost GPU hours", 5, "hybrid")
        self.assertIn("lexical", res[0].components)
        self.assertIn("dense", res[0].components)
        self.assertAlmostEqual(res[0].score, 0.4 * res[0].components["lexical"] + 0.6 * res[0].components["dense"])

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            self.r.retrieve("x", 3, "magic")

    def test_filters_year_author_type_method(self):
        res = self.r.retrieve("augmentation accuracy", 20, "hybrid", Filters(year_max=2021))
        self.assertTrue(res and {sc.chunk.paper_id for sc in res} == {"paper_d"})
        res = self.r.retrieve("accuracy", 20, "hybrid", Filters(authors=["haddad"]))
        self.assertEqual({sc.chunk.paper_id for sc in res}, {"paper_a", "paper_f"})
        res = self.r.retrieve("energy", 20, "hybrid", Filters(study_types=["measurement"]))
        self.assertEqual({sc.chunk.paper_id for sc in res}, {"paper_h"})
        res = self.r.retrieve("accuracy", 20, "hybrid", Filters(methods=["MixUp"]))
        self.assertTrue(res and all("mixup" in (sc.chunk.text + sc.chunk.title).lower() for sc in res))
        self.assertEqual(self.r.retrieve("accuracy", 20, "hybrid", Filters(year_min=2030)), [])

    def test_multi_query_fusion_is_deterministic_and_bounded(self):
        qs = expand_query("How robust are transformers to image corruptions?", ["robustness"])
        self.assertGreaterEqual(len(qs), 2)
        a = self.r.multi_retrieve(qs, 10)
        b = self.r.multi_retrieve(qs, 10)
        self.assertEqual([x.chunk.chunk_id for x in a], [x.chunk.chunk_id for x in b])
        self.assertLessEqual(len(a), 10)
        self.assertIn("rrf", a[0].components)

    def test_french_query_is_translated_for_retrieval(self):
        res = self.r.retrieve("Quel est le coût énergétique ?", 3, "hybrid")
        self.assertEqual(res[0].chunk.paper_id, "paper_h")

    def test_rerank_top20_to_top5(self):
        cands = self.r.retrieve("transformer training cost", 20, "hybrid")
        top = self.r.rerank("transformer training cost", cands, 5)
        self.assertEqual(len(top), 5)
        self.assertTrue(all("rerank" in sc.components for sc in top))
        self.assertTrue(all(top[i].score >= top[i + 1].score for i in range(4)))

    def test_targeted_queries_use_missing_facets(self):
        qs = targeted_queries("transformers accuracy", ["limitation"])
        self.assertTrue(qs and "limitation" in qs[0])


if __name__ == "__main__":
    unittest.main()
