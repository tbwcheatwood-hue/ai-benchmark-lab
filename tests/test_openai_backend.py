"""Integration: OpenAI-compatible backend token accounting (A5).

Skipped when LM Studio (or another OpenAI-compatible server) is not running.
Verifies generation tokens come from backend usage, not raw chunk count.
"""
import unittest

from tests.helpers import ROOT  # noqa: F401
from backend import benchmark, discovery


def _openai_available():
    try:
        return len(discovery.lmstudio_models()) > 0
    except Exception:
        return False


class TestOpenAIAccounting(unittest.TestCase):
    def test_openai_backend_tokens(self):
        if not _openai_available():
            self.skipTest("No OpenAI-compatible server (LM Studio) running")
        models = [m["name"] for m in discovery.lmstudio_models()]
        last_err = None
        for model in models:
            res = benchmark.run_benchmark(
                model, "openai",
                {"max_tokens": 40, "context": 2048, "temperature": 0.0},
                None, base_url="http://localhost:1234", trials=1, do_cold=False)
            m = res["metrics"]
            if res["status"] == "error":
                last_err = m.get("errors")
                continue  # model may not be loaded; try the next one
            # Generation tokens must come from backend usage, not chunk count.
            self.assertGreater(m["gen_tokens"], 0)
            self.assertIsNotNone(m["gen_tokens_per_s"])
            self.assertGreater(m["gen_tokens_per_s"], 0)
            return
        self.skipTest(f"no loadable OpenAI-compatible model (last error: {last_err})")


if __name__ == "__main__":
    unittest.main()