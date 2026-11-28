"""Unit tests: SQLite persistence round-trips."""
import unittest

from tests.helpers import use_temp_db  # noqa: F401
from backend import db


class TestDB(unittest.TestCase):
    def setUp(self):
        use_temp_db()

    def test_benchmark_roundtrip(self):
        bid = db.add_benchmark({
            "model": "m1", "backend": "ollama", "profile": "quick",
            "config_fingerprint": "fp1", "metrics": {"gen_tokens_per_s": 42.0},
            "telemetry": {"per_gpu_vram_peak_mb": {"0": 1000}}, "status": "complete",
        })
        got = db.get_benchmark(bid)
        self.assertEqual(got["model"], "m1")
        self.assertEqual(got["metrics"]["gen_tokens_per_s"], 42.0)
        self.assertEqual(got["telemetry"]["per_gpu_vram_peak_mb"]["0"], 1000)

    def test_capability_roundtrip(self):
        cid = db.add_capability_result({
            "model": "m1", "suite": "core-v1", "category": "mathematics",
            "prompt": "q", "response": "403", "score": 1.0, "max_score": 1.0,
            "passed": True, "scoring": {"rule": "x"}, "subjective": False,
        })
        rows = db.list_capability_results(model="m1")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], cid)
        self.assertTrue(rows[0]["passed"])

    def test_catalog_upsert(self):
        db.upsert_catalog("ollama", "mm", {"name": "mm", "parameter_count_b": 7})
        db.upsert_catalog("ollama", "mm", {"name": "mm", "parameter_count_b": 8})
        rows = db.get_catalog(source="ollama")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["parameter_count_b"], 8)

    def test_queue_lifecycle(self):
        qid = db.create_queue("q", {"models": [{"name": "a"}]})
        db.update_queue(qid, status="running", progress=0.5, current="a")
        q = db.get_queue(qid)
        self.assertEqual(q["status"], "running")
        self.assertEqual(q["spec"]["models"][0]["name"], "a")

    def test_optimization(self):
        db.add_optimization({"model": "m", "hardware_fingerprint": "fp",
                             "config": {"context": 4096}, "metrics": {}, "score": 1.5})
        rows = db.list_optimizations(model="m")
        self.assertEqual(rows[0]["score"], 1.5)

    def test_settings(self):
        db.set_setting("k", {"a": 1})
        self.assertEqual(db.get_setting("k"), {"a": 1})


if __name__ == "__main__":
    unittest.main()