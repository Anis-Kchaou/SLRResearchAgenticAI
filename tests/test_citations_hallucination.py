import unittest

from slr.agents.verifier import EvidenceVerifier, parse_claims
from slr.models import Answer, abstain_message

from .helpers import sample_service

T = "ResNet-Lite"


class TestCitations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = sample_service()
        cls.v = EvidenceVerifier(cls.svc.index)

    def test_valid_citation_is_supported(self):
        res = self.v.verify_text(f"- ResNet-Lite achieves 92.1% top-1 accuracy on ImageNet-100. [{T}, page 3, chunk paper_a_p3_c0]")
        self.assertEqual(len(res.claims), 1)
        self.assertTrue(res.claims[0].supported)
        self.assertEqual(res.citation_accuracy, 1.0)
        self.assertEqual(res.claims[0].support_score, 1.0)

    def test_nonexistent_chunk_is_flagged(self):
        res = self.v.verify_text(f"- ResNet-Lite achieves 92.1% top-1 accuracy. [{T}, page 3, chunk paper_z_p3_c0]")
        c = res.claims[0]
        self.assertFalse(c.supported)
        self.assertTrue(any("inexistant" in i for i in c.issues))
        self.assertEqual(res.citation_accuracy, 0.0)

    def test_wrong_page_is_flagged(self):
        res = self.v.verify_text(f"- ResNet-Lite achieves 92.1% top-1 accuracy. [{T}, page 2, chunk paper_a_p3_c0]")
        self.assertFalse(res.claims[0].supported)
        self.assertTrue(any("page incorrecte" in i for i in res.claims[0].issues))

    def test_invented_number_is_hallucination(self):
        res = self.v.verify_text(f"- ResNet-Lite achieves 99.9% top-1 accuracy on ImageNet-100. [{T}, page 3, chunk paper_a_p3_c0]")
        self.assertFalse(res.claims[0].supported)
        self.assertTrue(any("99.9" in i for i in res.claims[0].issues))

    def test_claim_not_supported_by_cited_chunk(self):
        res = self.v.verify_text(f"- Quantum annealing outperforms every other optimization strategy. [{T}, page 3, chunk paper_a_p3_c0]")
        self.assertFalse(res.claims[0].supported)
        self.assertLess(res.claims[0].support_score, 0.6)

    def test_numeric_claim_without_citation_rejected(self):
        res = self.v.verify_text("Transformers reach 97% accuracy on every dataset ever tested.")
        self.assertEqual(len(res.claims), 1)
        self.assertFalse(res.claims[0].supported)

    def test_hallucination_rate_and_mixed_paragraph(self):
        text = (f"ResNet-Lite achieves 92.1% top-1 accuracy on ImageNet-100 [{T}, page 3, chunk paper_a_p3_c0]. "
                f"The transformer reaches 99.0% accuracy on CIFAR-100 [VT, page 3, chunk paper_b_p3_c0].")
        res = self.v.verify_text(text)
        self.assertEqual(len(res.claims), 2)
        self.assertEqual([c.supported for c in res.claims], [True, False])
        self.assertAlmostEqual(res.hallucination_rate, 0.5)
        self.assertAlmostEqual(res.grounded_ratio, 0.5)

    def test_multiple_citations_on_one_claim(self):
        text = ("Transformers reach 95.0% accuracy on CIFAR-100 [VT, page 3, chunk paper_b_p3_c0]"
                "[VT, page 1, chunk paper_b_p1_c0]")
        claims = parse_claims(text)
        self.assertEqual(len(claims), 1)
        self.assertEqual(len(claims[0].citations), 2)

    def test_abstention_message_is_not_a_claim(self):
        self.assertEqual(parse_claims(abstain_message("fr")), [])
        self.assertEqual(parse_claims(abstain_message("en")), [])
        res = self.v.verify_answer(Answer("RQ.1", abstain_message("en"), abstained=True))
        self.assertEqual(res.claims, [])


class TestAnswersFromPipelineAreGrounded(unittest.TestCase):
    def test_every_pipeline_answer_has_valid_citations(self):
        svc = sample_service()
        v = EvidenceVerifier(svc.index)
        for q in ["What accuracy does ResNet-Lite reach on ImageNet-100?", "How much energy does training a transformer consume compared with a CNN?",
                  "Quelle est la précision du modèle hybride sur ImageNet-100 ?"]:
            for mode in ("fixed", "hybrid", "agentic", "agentic_rerank"):
                res = svc.ask(q, mode, log=False)
                check = v.verify_text(res["answer_text"])
                self.assertEqual(check.citation_accuracy, 1.0, (q, mode))
                self.assertEqual(check.hallucination_rate, 0.0, (q, mode))

    def test_verifier_node_drops_unsupported_claims(self):
        svc = sample_service()
        pipe = svc.pipeline("agentic")
        # on force une réponse contenant une affirmation inventée avant le noeud vérificateur
        state = pipe.new_state(question="What accuracy does ResNet-Lite reach on ImageNet-100?")
        state = pipe.n_planner(state)
        w = state.work["RQ.1"]
        w.answer = Answer("RQ.1", f"- ResNet-Lite achieves 92.1% top-1 accuracy on ImageNet-100. [{T}, page 3, chunk paper_a_p3_c0]\n"
                                 f"- ResNet-Lite achieves 99.9% top-1 accuracy on ImageNet-100. [{T}, page 3, chunk paper_a_p3_c0]", "en")
        state = pipe.n_verifier(state)
        self.assertEqual(w.dropped_claims, 1)
        self.assertNotIn("99.9", w.answer.text)
        self.assertIn("92.1", w.answer.text)

    def test_all_unsupported_leads_to_abstention(self):
        svc = sample_service()
        pipe = svc.pipeline("agentic")
        state = pipe.n_planner(pipe.new_state(question="What accuracy does ResNet-Lite reach on ImageNet-100?"))
        w = state.work["RQ.1"]
        w.answer = Answer("RQ.1", f"- ResNet-Lite achieves 12.3% top-1 accuracy. [{T}, page 3, chunk paper_a_p3_c0]", "en")
        pipe.n_verifier(state)
        self.assertTrue(w.abstained)
        self.assertEqual(w.answer.text, abstain_message("en"))


if __name__ == "__main__":
    unittest.main()
