"""Integration tests: live discovery from real sources (skipped if offline)."""
import unittest

from tests.helpers import ROOT, hf_available, ollama_available  # noqa: F401
from backend import discovery


class TestDiscoveryLive(unittest.TestCase):
    def test_ollama_installed(self):
        if not ollama_available():
            self.skipTest("Ollama not running")
        ms = discovery.ollama_installed()
        self.assertIsInstance(ms, list)
        if ms:
            m = ms[0]
            for f in ("name", "source", "verified_at"):
                self.assertIn(f, m)
            self.assertEqual(m["source"], "ollama")

    def test_hf_search(self):
        if not hf_available():
            self.skipTest("HuggingFace unreachable")
        ms = discovery.hf_search("qwen", limit=5)
        self.assertTrue(any(m["source"] == "huggingface" for m in ms))
        for m in ms:
            self.assertTrue(m["name"])  # real repo id
            self.assertIn("url", m)

    def test_lmstudio_optional(self):
        ms = discovery.lmstudio_models()
        # May be empty if not running; must not raise.
        self.assertIsInstance(ms, list)

    def test_discover_all_caches(self):
        from tests.helpers import use_temp_db
        use_temp_db()
        res = discovery.discover_all(include_hf=hf_available(), hf_query="llama", include_ollama_lib=False)
        self.assertIn("ollama", res)
        # after discovery, catalog should have entries if any source responded
        from backend import db
        cat = db.get_catalog(limit=50)
        self.assertIsInstance(cat, list)


if __name__ == "__main__":
    unittest.main()