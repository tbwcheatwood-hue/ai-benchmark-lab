"""Unit tests: capability validators are deterministic; sandbox executes code."""
import unittest

from tests.helpers import ROOT  # noqa: F401
from backend import capabilities as C


class TestValidators(unittest.TestCase):
    def test_reasoning(self):
        case = C._case_reasoning()
        s, mx, ok, _ = case["validate"]("yes")
        self.assertEqual(s, 1.0); self.assertTrue(ok)
        s2, _, ok2, _ = case["validate"]("no")
        self.assertEqual(s2, 0.0); self.assertFalse(ok2)

    def test_math(self):
        case = C._case_math()
        s, _, ok, _ = case["validate"]("403")
        self.assertEqual(s, 1.0); self.assertTrue(ok)

    def test_json_valid(self):
        case = C._case_json()
        good = '{"name":"A","age":30,"tags":["x","y"]}'
        s, _, ok, _ = case["validate"](good)
        self.assertEqual(s, 1.0); self.assertTrue(ok)

    def test_json_invalid(self):
        case = C._case_json()
        s, _, ok, _ = case["validate"]("not json")
        self.assertEqual(s, 0.0); self.assertFalse(ok)

    def test_instruction_three_colors(self):
        case = C._case_instruction()
        s, _, ok, _ = case["validate"]("red green blue")
        self.assertEqual(s, 1.0); self.assertTrue(ok)
        s2, _, ok2, _ = case["validate"]("red green")
        self.assertFalse(ok2)

    def test_factual(self):
        case = C._case_factual()
        s, _, ok, _ = case["validate"]("Au")
        self.assertEqual(s, 1.0); self.assertTrue(ok)

    def test_hallucination_abstain(self):
        case = C._case_hallucination()
        s, _, ok, _ = case["validate"]("unknown")
        self.assertEqual(s, 1.0); self.assertTrue(ok)

    def test_tool_call(self):
        case = C._case_tool_text()
        good = '{"tool":"get_weather","arguments":{"city":"Paris"}}'
        s, _, ok, _ = case["validate"](good)
        self.assertEqual(s, 1.0); self.assertTrue(ok)

    def test_subjective_labeled(self):
        case = C._case_creative()
        self.assertTrue(case["subjective"])
        s, _, _, scoring = case["validate"]("The lamp flickered. Something moved in the dark.")
        self.assertTrue(scoring.get("subjective"))

    def test_context_needle(self):
        case = C._case_context()
        s, _, ok, _ = case["validate"]("The passcode is purple-42.")
        self.assertEqual(s, 1.0); self.assertTrue(ok)


class TestSandbox(unittest.TestCase):
    def test_correct_code_passes(self):
        code = "def solution(a,b):\n    return [a+b, a*b]\n"
        res = C._sandbox_run(code, [((2, 3), [5, 6]), ((4, 5), [9, 20])])
        self.assertEqual(res["passed"], 2)
        self.assertEqual(res["total"], 2)

    def test_wrong_code_fails(self):
        code = "def solution(a,b):\n    return [a-b, a*b]\n"
        res = C._sandbox_run(code, [((2, 3), [5, 6])])
        self.assertEqual(res["passed"], 0)

    def test_timeout_isolated(self):
        code = "def solution(a):\n    while True: pass\n"
        res = C._sandbox_run(code, [((1,), 1)], timeout=1.0)
        self.assertEqual(res["passed"], 0)
        self.assertIn("error", res)


if __name__ == "__main__":
    unittest.main()