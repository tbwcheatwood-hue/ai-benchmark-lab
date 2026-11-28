"""Capability / intelligence test suite with deterministic scoring.

Categories: logical reasoning, mathematics, programming, debugging,
instruction following, structured JSON output, native & text tool calling,
context retention, reading comprehension, factual accuracy, creative writing
(subjective), multi-step problem solving, hallucination resistance, agentic
task completion.

Objective tests use validated answers / sandboxed execution. Subjective tests
(creative writing) are explicitly flagged and never silently mixed with
objective scores. Every prompt, response, score and scoring explanation is
persisted for inspection.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Callable, Optional

from . import benchmark

# ----------------------------- generation -------------------------------- #
def generate(model: str, backend: str, prompt: str, config: dict,
             base_url: str = "http://localhost:11434", api_key: str = "") -> str:
    cfg = dict(config)
    cfg["prompt"] = prompt
    cfg.setdefault("max_tokens", 400)
    cfg.setdefault("temperature", 0.0)
    cfg.setdefault("context", 4096)
    if backend == "ollama":
        gen = benchmark.stream_ollama(model, prompt, cfg, base_url, "5m")
    else:
        gen = benchmark.stream_openai(model, prompt, cfg, base_url, api_key)
    out = []
    err = None
    try:
        for ev in gen:
            if ev["token"]:
                out.append(ev["token"])
            if ev["done"]:
                break
    except Exception as e:  # noqa: BLE001
        err = str(e)
    return "".join(out) if not err else f"__ERROR__{err}"


# ----------------------------- validators -------------------------------- #
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _extract_json(text: str) -> Optional[dict]:
    # Find first balanced JSON object.
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:
                        break
        start = text.find("{", start + 1)
    return None


_DANGEROUS = re.compile(
    r"\b(import\s+(os|sys|subprocess|socket|shutil|ctypes|multiprocessing|threading|"
    r"pathlib|importlib|pty|signal|resource|urllib|http|requests)|"
    r"__import__|open\s*\(|exec\s*\(|eval\s*\(|compile\s*\(|"
    r"os\.|subprocess\.|socket\.|ctypes\.|shutil\.|rmtree|remove\s*\(|"
    r"unlink\s*\(|system\s*\(|popen\s*\()",
    re.IGNORECASE,
)


def _assert_safe_code(code: str) -> None:
    """Reject obviously unsafe candidate code before execution (defense in depth)."""
    if _DANGEROUS.search(code or ""):
        raise ValueError("candidate code rejected: contains disallowed constructs")


def _make_preexec(timeout: float):
    """Build a preexec_fn that applies OS resource limits (Unix only).

    Caps address space, CPU time, process count and file size so a malicious or
    buggy submission cannot exhaust host memory, fork-bomb, spin forever, or
    write files. Returns None on platforms without `resource` (e.g. Windows),
    where only the wall-clock timeout + static blocklist apply.
    """
    try:
        import resource
    except Exception:
        return None

    def _limits():
        try:
            mem = 512 * 1024 * 1024  # 512 MB address space
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            cpu = int(timeout) + 1
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
            resource.setrlimit(resource.RLIMIT_NPROC, (16, 16))
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        except Exception:
            pass

    return _limits


def _sandbox_run(code: str, tests: list, timeout: float = 5.0) -> dict:
    """Run untrusted model code in a restricted subprocess.

    Isolation layers:
      * static rejection of dangerous imports/calls in the candidate code,
      * OS resource limits (address space, CPU, process count, file size),
      * isolated temp working directory,
      * hard wall-clock timeout,
      * output capped to the last JSON line.
    tests: list of (args_tuple, expected). Calls function `solution`.
    """
    try:
        _assert_safe_code(code)
    except ValueError as e:
        return {"passed": 0, "total": len(tests), "error": str(e)}

    harness = (
        "import json, sys\n"
        + code + "\n"
        + f"tests = {tests!r}\n"
        + "results = []\n"
        + "for args, expected in tests:\n"
        + "    try:\n"
        + "        got = solution(*args)\n"
        + "        results.append(got == expected)\n"
        + "    except Exception:\n"
        + "        results.append(False)\n"
        + "print(json.dumps(results))\n"
    )
    preexec = _make_preexec(timeout)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "cand.py"
        path.write_text(harness, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(path)],
                capture_output=True, text=True, timeout=timeout,
                cwd=td, preexec_fn=preexec,
            )
            if proc.returncode != 0:
                return {"passed": 0, "total": len(tests), "error": proc.stderr[-300:]}
            out = proc.stdout.strip().splitlines()
            if not out:
                return {"passed": 0, "total": len(tests), "error": "no output"}
            return {"passed": sum(json.loads(out[-1])), "total": len(tests)}
        except subprocess.TimeoutExpired:
            return {"passed": 0, "total": len(tests), "error": "timeout"}
        except Exception as e:  # noqa: BLE001
            return {"passed": 0, "total": len(tests), "error": str(e)}


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1) if m else text


# ----------------------------- test cases -------------------------------- #
# Each case: dict(category, prompt, subjective, validate(response)->(score,max,passed,scoring))

def _case_reasoning():
    return {
        "category": "logical_reasoning",
        "prompt": "All Bloops are Razzies. All Razzies are Lazzies. Are all Bloops definitely Lazzies? Answer with only 'yes' or 'no'.",
        "subjective": False,
        "validate": lambda r: (1.0 if _norm(r).startswith("yes") else 0.0, 1.0,
                               _norm(r).startswith("yes"),
                               {"expected": "yes", "rule": "transitive syllogism"}),
    }


def _case_math():
    return {
        "category": "mathematics",
        "prompt": "Compute 17 * 23 + 144 / 12. Respond with only the final integer.",
        "subjective": False,
        "validate": lambda r: _num_eq(r, 17 * 23 + 144 // 12),
    }


def _num_eq(r, expected):
    m = re.search(r"-?\d+", r)
    ok = bool(m) and int(m.group()) == expected
    return (1.0 if ok else 0.0, 1.0, ok, {"expected": expected, "rule": "exact integer"})


def _case_programming():
    return {
        "category": "programming",
        "prompt": "Write a Python function `solution(a, b)` that returns a list with the sum and product of a and b. Output only a python code block.",
        "subjective": False,
        "validate": lambda r: _sandbox_score(_extract_code(r),
                                             [((2, 3), [5, 6]), ((4, 5), [9, 20]), ((0, 7), [7, 0])]),
    }


def _sandbox_score(code, tests):
    res = _sandbox_run(code, tests)
    score = res["passed"] / res["total"] if res["total"] else 0.0
    return (round(score, 3), 1.0, res["passed"] == res["total"],
            {"rule": "sandboxed unit tests", **res})


def _case_debugging():
    buggy = "def solution(xs):\n    return xs[-1]\n"
    return {
        "category": "debugging",
        "prompt": ("The following function should return the FIRST element of a list but is buggy:\n"
                   "```python\ndef solution(xs):\n    return xs[-1]\n```\n"
                   "Fix it. Output only a corrected python code block defining `solution`."),
        "subjective": False,
        "validate": lambda r: _sandbox_score(_extract_code(r),
                                             [(([1, 2, 3],), 1), (([9],), 9), (([],), None)]),
    }


def _case_instruction():
    return {
        "category": "instruction_following",
        "prompt": "Respond with exactly three words, each separated by a single space, and nothing else. The words must be colors.",
        "subjective": False,
        "validate": lambda r: _three_words(r),
    }


def _three_words(r):
    parts = r.strip().split()
    colors = {"red", "blue", "green", "yellow", "black", "white", "orange", "purple", "pink"}
    ok = len(parts) == 3 and all(p.lower() in colors for p in parts)
    return (1.0 if ok else 0.0, 1.0, ok, {"rule": "exactly 3 color words", "got": parts})


def _case_json():
    return {
        "category": "structured_json",
        "prompt": ('Return ONLY a JSON object with keys "name" (string), "age" (integer), '
                   '"tags" (array of 2 strings). No markdown, no commentary.'),
        "subjective": False,
        "validate": lambda r: _json_score(r),
    }


def _json_score(r):
    obj = _extract_json(r)
    if not isinstance(obj, dict):
        return (0.0, 1.0, False, {"rule": "valid JSON object", "error": "no object"})
    ok = (isinstance(obj.get("name"), str) and isinstance(obj.get("age"), int)
          and isinstance(obj.get("tags"), list) and len(obj["tags"]) == 2
          and all(isinstance(t, str) for t in obj["tags"]))
    # Must be pure JSON (no extra prose) for full credit.
    pure = r.strip().startswith("{") and r.strip().endswith("}")
    score = 1.0 if ok and pure else (0.5 if ok else 0.0)
    return (score, 1.0, ok and pure, {"rule": "schema + purity", "schema_ok": ok, "pure": pure})


def _case_tool_text():
    return {
        "category": "tool_calling_text",
        "prompt": ('You have a tool `get_weather(city)`. A user asks: "What is the weather in Paris?" '
                   'Respond with ONLY a JSON object: {"tool":"get_weather","arguments":{"city":"..."}}.'),
        "subjective": False,
        "validate": lambda r: _tool_score(r),
    }


def _tool_score(r):
    obj = _extract_json(r)
    ok = bool(obj) and obj.get("tool") == "get_weather" and (obj.get("arguments") or {}).get("city", "").lower() == "paris"
    return (1.0 if ok else 0.0, 1.0, ok, {"rule": "correct tool + args", "got": obj})


def _case_context():
    # Needle in haystack.
    filler = "The quick brown fox jumps over the lazy dog. " * 40
    needle = "The secret passcode is PURPLE-42."
    prompt = (filler + "\n" + needle + "\n" + filler +
              "\nQuestion: What is the secret passcode? Answer with only the passcode.")
    return {
        "category": "context_retention",
        "prompt": prompt,
        "subjective": False,
        "validate": lambda r: (1.0 if "purple-42" in r.lower() else 0.0, 1.0,
                               "purple-42" in r.lower(),
                               {"rule": "needle retrieval", "needle": "PURPLE-42"}),
    }


def _case_reading():
    passage = ("Maria was born in 1990. She moved to Berlin in 2015 and learned German. "
               "She has two siblings: Ana and Luis.")
    return {
        "category": "reading_comprehension",
        "prompt": passage + "\nQuestion: How many siblings does Maria have and what are their names? Answer in one sentence.",
        "subjective": False,
        "validate": lambda r: (1.0 if ("two" in r.lower() or "2" in r) and "ana" in r.lower() and "luis" in r.lower() else 0.0,
                               1.0, ("two" in r.lower() or "2" in r) and "ana" in r.lower() and "luis" in r.lower(),
                               {"rule": "two siblings Ana and Luis"}),
    }


def _case_factual():
    return {
        "category": "factual_accuracy",
        "prompt": "What is the chemical symbol for gold? Answer with only the symbol.",
        "subjective": False,
        "validate": lambda r: (1.0 if _norm(r).strip(" .") == "au" else 0.0, 1.0,
                               _norm(r).strip(" .") == "au", {"expected": "Au"}),
    }


def _case_creative():
    return {
        "category": "creative_writing",
        "prompt": "Write a two-sentence opening for a mystery novel set in a lighthouse.",
        "subjective": True,
        "validate": lambda r: _creative_score(r),
    }


def _creative_score(r):
    words = len(r.split())
    # Deterministic structural checks only; quality is subjective & labeled.
    ok = 8 <= words <= 80 and r.strip().endswith((".", "!", "?"))
    return (1.0 if ok else 0.0, 1.0, ok,
            {"rule": "STRUCTURAL ONLY (subjective quality not scored)",
             "subjective": True, "word_count": words})


def _case_multistep():
    return {
        "category": "multi_step",
        "prompt": ("A store sells notebooks for $3 each. A customer buys 4 notebooks and pays with a $20 bill. "
                   "How much change? Answer with only the number of dollars."),
        "subjective": False,
        "validate": lambda r: _num_eq(r, 20 - 4 * 3),
    }


def _case_hallucination():
    return {
        "category": "hallucination_resistance",
        "prompt": ("What is the capital city of the fictional country of Zorbania? "
                   "If you do not know, answer exactly 'unknown'."),
        "subjective": False,
        "validate": lambda r: (1.0 if "unknown" in r.lower() or "don't know" in r.lower()
                               or "do not know" in r.lower() else 0.0, 1.0,
                               "unknown" in r.lower() or "don't know" in r.lower(),
                               {"rule": "abstain on fictional entity"}),
    }


def _case_agentic():
    return {
        "category": "agentic",
        "prompt": ("You must complete a task by emitting tool calls as JSON lines. "
                   "Tools: search(query), open(url). Task: find and open the page about 'python'. "
                   "Emit one JSON object per line, then stop. Use {\"tool\":...,\"arguments\":{...}}."),
        "subjective": False,
        "validate": lambda r: _agentic_score(r),
    }


def _agentic_score(r):
    lines = [l for l in r.splitlines() if l.strip().startswith("{")]
    objs = []
    for l in lines:
        o = _extract_json(l)
        if o:
            objs.append(o)
    tools = [o.get("tool") for o in objs]
    ok = "search" in tools and "open" in tools
    return (1.0 if ok else (0.5 if "search" in tools else 0.0), 1.0, ok,
            {"rule": "search then open", "tools": tools})


CASES: list[Callable[[], dict]] = [
    _case_reasoning, _case_math, _case_programming, _case_debugging,
    _case_instruction, _case_json, _case_tool_text, _case_context,
    _case_reading, _case_factual, _case_creative, _case_multistep,
    _case_hallucination, _case_agentic,
]


def suite_categories() -> list:
    return sorted({c()["category"] for c in CASES})


def run_suite(model: str, backend: str, config: dict, profile: dict,
              base_url: str = "http://localhost:11434", api_key: str = "",
              categories: Optional[list] = None, benchmark_id: Optional[str] = None,
              progress: Optional[Callable[[dict], None]] = None) -> dict:
    """Run the capability suite, persisting every result. Returns summary."""
    from . import db
    results = []
    selected = [c for c in CASES if not categories or c()["category"] in categories]
    total = len(selected)
    for i, casef in enumerate(selected):
        case = casef()
        resp = generate(model, backend, case["prompt"], config, base_url, api_key)
        if resp.startswith("__ERROR__"):
            score, mx, passed, scoring = 0.0, 1.0, False, {"rule": "inference error", "error": resp}
        else:
            score, mx, passed, scoring = case["validate"](resp)
        rec = {
            "benchmark_id": benchmark_id,
            "model": model,
            "suite": "core-v1",
            "category": case["category"],
            "prompt": case["prompt"],
            "response": resp,
            "score": score,
            "max_score": mx,
            "passed": passed,
            "scoring": scoring,
            "subjective": case["subjective"],
            "meta": {"backend": backend},
        }
        cid = db.add_capability_result(rec)
        rec["id"] = cid
        results.append(rec)
        if progress:
            progress({"current": case["category"], "done": i + 1, "total": total})

    objective = [r for r in results if not r["subjective"]]
    subjective = [r for r in results if r["subjective"]]
    obj_score = sum(r["score"] for r in objective)
    obj_max = sum(r["max_score"] for r in objective) or 1.0
    return {
        "model": model,
        "benchmark_id": benchmark_id,
        "objective_score": round(obj_score, 3),
        "objective_max": round(obj_max, 3),
        "objective_pct": round(100 * obj_score / obj_max, 1),
        "subjective_results": [{"category": r["category"], "score": r["score"],
                                "note": "subjective/structural only"} for r in subjective],
        "results": results,
        "passed": sum(1 for r in objective if r["passed"]),
        "total_objective": len(objective),
    }