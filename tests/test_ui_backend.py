import unittest

from slr.ui.backend import RemoteBackend


class FakeResponse:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def raise_for_status(self):
        pass

    def iter_lines(self, decode_unicode=True):
        return iter(self.lines)


class FakeHttp:
    def __init__(self, response):
        self.response = response
        self.call = None

    def post(self, url, **kwargs):
        self.call = (url, kwargs)
        return self.response


class TestRemoteBackendProgress(unittest.TestCase):
    def test_ask_stream_dispatches_progress_and_returns_result(self):
        response = FakeResponse([
            "event: progress",
            'data: {"status":"tool_started","node":"planner","tool":"Ollama","message":"started"}',
            "",
            "event: result",
            'data: {"answer_text":"ok"}',
            "",
        ])
        backend = RemoteBackend.__new__(RemoteBackend)
        backend.base = "http://localhost:8000"
        backend.http = FakeHttp(response)
        events = []

        result = backend.ask("Question?", progress_callback=events.append)

        self.assertEqual(result, {"answer_text": "ok"})
        self.assertEqual(events[0]["tool"], "Ollama")
        self.assertEqual(backend.http.call[0], "http://localhost:8000/ask/stream")
        self.assertTrue(backend.http.call[1]["stream"])
        self.assertEqual(backend.http.call[1]["json"]["question"], "Question?")

    def test_stream_error_is_reported_to_the_caller(self):
        response = FakeResponse([
            "event: error",
            'data: {"message":"RuntimeError: backend failed"}',
            "",
        ])
        backend = RemoteBackend.__new__(RemoteBackend)
        backend.base = "http://localhost:8000"
        backend.http = FakeHttp(response)

        with self.assertRaisesRegex(RuntimeError, "backend failed"):
            backend.ask("Question?", progress_callback=lambda event: None)


if __name__ == "__main__":
    unittest.main()
