"""Integration test: real inference benchmark against an installed model.

Skipped when Ollama is unavailable. Uses the smallest installed model. This
executes genuine inference and asserts measurements are real (tokens > 0).
"""
import unittest

from tests.helpers import ROOT, ollama_available, first_ollama_model  # noqa: F401
from backend import benchmark, hardware


class TestBenchmarkLive(unittest.TestCase):
    def test_real_inference(self):
        if not ollama_available():
            self.skipTest("Ollama not running")
        model = first_ollama_model()
        if not model:
            self.skipTest("no installed models")
        prof = hardware.detect_all()
        res = benchmark.run_benchmark(model, "ollama",
                                      {"max_tokens": 40, "context": 2048, "temperature": 0.0},
                                      prof, trials=1, do_cold=False)
        m = res["metrics"]
        self.assertIn(res["status"], ("complete", "partial"))
        self.assertIsNone(res["error"])
        # Genuine generation must produce tokens and a measurable speed.
        self.assertGreater(m["gen_tokens"], 0)
        self.assertIsNotNone(m["gen_tokens_per_s"])
        self.assertGreater(m["gen_tokens_per_s"], 0)
        self.assertIsNotNone(m["ttft_s"])
        # Telemetry must include per-GPU independent VRAM (if GPU present).
        if prof["gpu"]:
            self.assertIsInstance(res["telemetry"]["per_gpu_vram_peak_mb"], dict)
            for idx, v in res["telemetry"]["per_gpu_vram_peak_mb"].items():
                self.assertIsInstance(int(idx), int)


if __name__ == "__main__":
    unittest.main()