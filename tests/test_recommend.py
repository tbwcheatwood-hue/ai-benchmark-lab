"""Unit tests: deterministic recommendation engine with synthetic models.

Synthetic models here are clearly fake test fixtures; they are never written to
the real catalog or shown as genuine data.
"""
import unittest

from tests.helpers import ROOT, use_temp_db  # noqa: F401
from backend import recommend


def fake_model(name, params_b, quant="Q4_K_M", size_bytes=None, tags=None, base_model=None):
    return {
        "name": name, "source": "test", "parameter_count_b": params_b,
        "quantization": quant, "size_bytes": size_bytes, "tags": tags or [],
        "base_model": base_model,
    }


class TestRecommend(unittest.TestCase):
    def setUp(self):
        # 2 GPUs x 6GB, 32GB RAM
        self.profile = {
            "ram": {"available_bytes": 20e9, "total_bytes": 32e9},
            "gpu": [
                {"index": 0, "vendor": "NVIDIA", "name": "RTX3050", "vram_total_mb": 6144, "vram_free_mb": 5800},
                {"index": 1, "vendor": "NVIDIA", "name": "RTX3050", "vram_total_mb": 6144, "vram_free_mb": 5800},
            ],
            "gpu_count": 2, "fingerprint": "test-fp",
        }

    def test_full_gpu(self):
        m = fake_model("tiny-1b", 1.0, size_bytes=1.2e9, tags=["chat"])
        c = recommend.classify(m, self.profile, 4096)
        self.assertEqual(c["class"], "full_gpu")

    def test_multi_gpu(self):
        # ~8GB needs more than one 5.8GB GPU but less than combined.
        m = fake_model("mid-8b", 8.0, size_bytes=8.0e9)
        c = recommend.classify(m, self.profile, 4096)
        self.assertEqual(c["class"], "multi_gpu")
        self.assertGreaterEqual(c["evidence"]["gpu_count"], 2)

    def test_cpu(self):
        # ~20GB fits in 20GB RAM (approx) but not GPUs -> hybrid or cpu
        m = fake_model("big-20b", 20.0, size_bytes=19e9)
        c = recommend.classify(m, self.profile, 4096)
        self.assertIn(c["class"], ("cpu", "hybrid"))

    def test_insufficient(self):
        m = fake_model("huge-200b", 200.0, size_bytes=200e9)
        c = recommend.classify(m, self.profile, 4096)
        self.assertEqual(c["class"], "insufficient")

    def test_unknown(self):
        m = {"name": "mystery", "source": "test"}  # no size/params
        c = recommend.classify(m, self.profile, 4096)
        self.assertEqual(c["class"], "unknown")

    def test_priority_coding(self):
        models = [
            fake_model("coder-7b", 7, size_bytes=7e9, tags=["code", "coder"]),
            fake_model("chat-7b", 7, size_bytes=7e9, tags=["chat"]),
        ]
        recs = recommend.recommend(models, self.profile, priority="coding", context=4096, limit=2)
        self.assertGreaterEqual(len(recs), 1)
        # coding model should rank first
        self.assertIn("coder", recs[0]["model"]["name"])

    def test_diversity(self):
        models = [fake_model(f"m{i}-7b", 7, size_bytes=7e9, tags=["chat"],
                             base_model="same-base") for i in range(6)]
        recs = recommend.recommend(models, self.profile, priority="general", limit=8)
        bases = {}
        for r in recs:
            b = r["model"].get("base_model")
            bases[b] = bases.get(b, 0) + 1
        self.assertLessEqual(max(bases.values()), 2, "no base model should dominate")

    def test_explanation_present(self):
        m = fake_model("x-7b", 7, size_bytes=7e9, tags=["chat"])
        recs = recommend.recommend([m], self.profile, priority="general", limit=1)
        self.assertIn("estimated", recs[0]["explanation"].lower())


if __name__ == "__main__":
    unittest.main()