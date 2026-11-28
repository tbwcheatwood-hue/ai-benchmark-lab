"""Regression tests for the security/architecture fixes (C1, C2, A5).

These assert the *fixes* behave correctly; they use synthetic fixtures only.
"""
import unittest

from tests.helpers import ROOT  # noqa: F401
from backend import capabilities as C


class TestSandboxHardening(unittest.TestCase):
    def test_dangerous_import_rejected(self):
        res = C._sandbox_run("import os\ndef solution(a):\n    return a\n", [((1,), 1)])
        self.assertEqual(res["passed"], 0)
        self.assertIn("rejected", res.get("error", ""))

    def test_os_system_rejected(self):
        res = C._sandbox_run("import os\ndef solution(a):\n    os.system('echo hi')\n    return a\n",
                             [((1,), 1)])
        self.assertEqual(res["passed"], 0)
        self.assertIn("rejected", res.get("error", ""))

    def test_safe_code_still_runs(self):
        res = C._sandbox_run("def solution(a, b):\n    return [a + b, a * b]\n",
                             [((2, 3), [5, 6])])
        self.assertEqual(res["passed"], 1)

    def test_memory_bomb_isolated(self):
        # A huge allocation must be contained (MemoryError caught) and must not
        # succeed or hang; the host is not exhausted.
        code = "def solution(a):\n    x = [0] * 10_000_000_000\n    return a\n"
        res = C._sandbox_run(code, [((1,), 1)], timeout=5.0)
        self.assertEqual(res["passed"], 0)


class TestDownloadPathSafety(unittest.TestCase):
    def test_traversal_filename_rejected(self):
        from backend import downloads
        with self.assertRaises(RuntimeError):
            downloads._safe_component("../evil", "filename")

    def test_traversal_repo_rejected(self):
        from backend import downloads
        with self.assertRaises(RuntimeError):
            downloads._safe_component("..", "repo segment")

    def test_valid_component_ok(self):
        from backend import downloads
        self.assertEqual(downloads._safe_component("model.gguf", "filename"), "model.gguf")


if __name__ == "__main__":
    unittest.main()