"""End-to-end test: boot the real HTTP server on an ephemeral port and exercise
the API + static frontend. Uses a temp DB so it never touches real data."""
import json
import threading
import unittest
import urllib.request

from tests.helpers import use_temp_db  # noqa: F401
from backend import server


class TestServerE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        use_temp_db()
        cls.httpd = server.make_server(host="127.0.0.1", port=0)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=15) as r:
            return r.status, r.read()

    def _post(self, path, body):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read())

    def test_health(self):
        s, b = self._get("/api/health")
        self.assertEqual(s, 200)
        self.assertTrue(json.loads(b)["ok"])

    def test_index_served(self):
        s, b = self._get("/")
        self.assertEqual(s, 200)
        self.assertIn(b"AI Benchmark Lab", b)

    def test_static_css(self):
        s, b = self._get("/styles.css")
        self.assertEqual(s, 200)
        self.assertIn(b"--accent", b)

    def test_hardware(self):
        s, b = self._get("/api/hardware")
        d = json.loads(b)
        self.assertIn("gpu", d)
        self.assertIn("fingerprint", d)

    def test_telemetry(self):
        s, b = self._get("/api/telemetry")
        d = json.loads(b)
        self.assertIn("gpus", d)

    def test_recommend(self):
        s, d = self._post("/api/recommend", {"priority": "general", "context": 4096,
                                             "limit": 3, "sources": ["ollama"]})
        self.assertEqual(s, 200)
        self.assertIn("recommendations", d)

    def test_leaderboard_empty(self):
        s, b = self._get("/api/leaderboard")
        d = json.loads(b)
        self.assertIn("boards", d)

    def test_benchmark_requires_model(self):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/benchmark",
            data=json.dumps({}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(req, timeout=10)
            self.fail("expected 400")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 400)

    def test_download_requires_confirmation(self):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/download",
            data=json.dumps({"source": "ollama", "target": "x"}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(req, timeout=10)
            self.fail("expected 428")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 428)

    def test_path_traversal_blocked(self):
        try:
            self._get("/../run.py")
            self.fail("expected traversal block")
        except urllib.error.HTTPError as e:
            self.assertIn(e.code, (403, 404))

    def test_cancel_route_wired(self):
        # A download job (nonexistent model) fails fast; the cancel route must
        # return the job dict (proves POST /api/jobs/<id>/cancel is routed).
        s, d = self._post("/api/download", {"source": "ollama", "target": "no-such-model",
                                            "confirm": True})
        jid = d["job_id"]
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/jobs/{jid}/cancel",
            data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10) as r:
            body = json.loads(r.read())
        self.assertIn("status", body)


if __name__ == "__main__":
    unittest.main()