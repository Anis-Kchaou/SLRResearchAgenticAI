import unittest

try:
    from fastapi.testclient import TestClient
    HAS_FASTAPI = True
except Exception:                                              # pragma: no cover
    HAS_FASTAPI = False

from .helpers import SAMPLE, sample_service


@unittest.skipUnless(HAS_FASTAPI, "fastapi (+ httpx) requis : pip install -e .[api,dev]")
class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from slr.api.main import app, set_service
        set_service(sample_service())
        cls.client = TestClient(app)

    def test_health_stats_papers(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/stats").json()["papers"], 8)
        self.assertEqual(len(self.client.get("/papers").json()), 8)
        self.assertEqual(self.client.get("/papers/nope").status_code, 404)

    def test_ask_and_validation(self):
        r = self.client.post("/ask", json={"question": "What accuracy does ResNet-Lite reach on ImageNet-100?"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("92.1", r.json()["answer_text"])
        self.assertEqual(self.client.post("/ask", json={"question": "ok?", "mode": "magic"}).status_code, 422)
        self.assertEqual(self.client.post("/ask", json={"question": "x"}).status_code, 422)

    def test_ask_stream_includes_progress_and_result_events(self):
        response = self.client.post(
            "/ask/stream",
            json={"question": "What accuracy does ResNet-Lite reach on ImageNet-100?"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("event: progress", response.text)
        self.assertIn("Heuristique locale", response.text)
        self.assertIn("HybridRetriever", response.text)
        self.assertIn("event: result", response.text)
        self.assertIn('"answer_text"', response.text)

    def test_upload_ingest(self):
        data = (SAMPLE / "paper_a.txt").read_bytes()
        r = self.client.post("/ingest", files=[("files", ("../../evil_name.txt", data, "text/plain"))])
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["papers_added"], 1)


if __name__ == "__main__":
    unittest.main()
