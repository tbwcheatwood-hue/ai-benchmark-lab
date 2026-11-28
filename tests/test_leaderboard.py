"""Unit tests: leaderboards use measured results only; untested are separate."""
import unittest

from tests.helpers import use_temp_db  # noqa: F401
from backend import db, leaderboard


class TestLeaderboard(unittest.TestCase):
    def setUp(self):
        use_temp_db()

    def test_empty(self):
        lb = leaderboard.generate(None, [{"name": "cand1"}])
        self.assertEqual(lb["boards"]["fastest"], [])
        self.assertEqual(len(lb["untested_candidates"]), 1)

    def test_ranked_and_candidates(self):
        # Two measured models
        for name, tps in (("fast", 80.0), ("slow", 10.0)):
            db.add_benchmark({
                "model": name, "backend": "ollama", "profile": "quick",
                "config_fingerprint": "fp", "status": "complete",
                "metrics": {"gen_tokens_per_s": tps, "ttft_s": 0.1, "total_duration_s": 1.0},
                "telemetry": {"per_gpu_vram_peak_mb": {"0": 2000}},
            })
        # capability results
        for name, sc in (("fast", 0.5), ("slow", 1.0)):
            db.add_capability_result({
                "model": name, "suite": "core", "category": "mathematics",
                "prompt": "q", "response": "r", "score": sc, "max_score": 1.0,
                "passed": sc == 1.0, "scoring": {}, "subjective": False,
            })
        lb = leaderboard.generate(None, [{"name": "fast"}, {"name": "slow"}, {"name": "untested"}])
        fastest = [r["model"] for r in lb["boards"]["fastest"]]
        self.assertEqual(fastest[0], "fast")
        # untested is a candidate, not in any ranked board
        names = [r.get("model") for r in lb["boards"]["fastest"]]
        self.assertNotIn("untested", names)
        self.assertIn("untested", [c["name"] for c in lb["untested_candidates"]])
        # best_coding/overall present
        self.assertIn("overall", lb["boards"])
        self.assertTrue(any(r["model"] == "slow" for r in lb["boards"]["best_reasoning"]))

    def test_error_runs_excluded(self):
        db.add_benchmark({
            "model": "broken", "backend": "ollama", "profile": "quick",
            "config_fingerprint": "fp", "status": "error", "metrics": {},
            "telemetry": None,
        })
        lb = leaderboard.generate(None, [])
        self.assertNotIn("broken", [r.get("model") for r in lb["boards"]["fastest"]])


if __name__ == "__main__":
    unittest.main()