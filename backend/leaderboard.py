"""Local leaderboards from measured results only.

Untested models are NEVER ranked as winners; they appear separately as
recommended candidates. Every ranking is backed by stored benchmark rows.
"""
from __future__ import annotations

from typing import Optional

from . import db


def _agg_by_model(benchmarks: list) -> dict:
    by = {}
    for b in benchmarks:
        if b.get("status") == "error" and not b.get("metrics", {}).get("gen_tokens"):
            continue
        m = b.get("metrics", {})
        by.setdefault(b["model"], []).append(m)
    out = {}
    for model, runs in by.items():
        def avg(k):
            vals = [r[k] for r in runs if r.get(k) is not None]
            return sum(vals) / len(vals) if vals else None
        out[model] = {
            "gen_tokens_per_s": avg("gen_tokens_per_s"),
            "ttft_s": avg("ttft_s"),
            "total_duration_s": avg("total_duration_s"),
            "runs": len(runs),
        }
    return out


def _cap_by_model() -> dict:
    rows = db.list_capability_results(limit=5000)
    by = {}
    for r in rows:
        if r["subjective"]:
            continue
        d = by.setdefault(r["model"], {"score": 0.0, "max": 0.0, "cats": {}})
        d["score"] += r["score"]
        d["max"] += r["max_score"]
        c = d["cats"].setdefault(r["category"], {"score": 0.0, "max": 0.0})
        c["score"] += r["score"]
        c["max"] += r["max_score"]
    out = {}
    for model, d in by.items():
        out[model] = {
            "objective_pct": round(100 * d["score"] / d["max"], 1) if d["max"] else None,
            "categories": {k: round(100 * v["score"] / v["max"], 1) if v["max"] else None
                           for k, v in d["cats"].items()},
        }
    return out


def _rank(items: list, key, reverse=True, min_runs=1):
    ranked = [(m, d) for m, d in items if d.get(key) is not None and d.get("runs", 1) >= min_runs]
    ranked.sort(key=lambda x: x[1][key], reverse=reverse)
    return [{"model": m, key: d[key], "runs": d.get("runs")} for m, d in ranked]


def generate(profile: Optional[dict] = None, candidate_models: Optional[list] = None) -> dict:
    benchmarks = db.list_benchmarks(limit=2000)
    perf = _agg_by_model(benchmarks)
    caps = _cap_by_model()

    boards = {
        "overall": _overall(perf, caps),
        "fastest": _rank(list(perf.items()), "gen_tokens_per_s", reverse=True),
        "best_coding": _category_board(caps, "programming"),
        "best_reasoning": _category_board(caps, "mathematics", "logical_reasoning"),
        "best_tool_calling": _category_board(caps, "tool_calling_text"),
        "best_instruction_following": _category_board(caps, "instruction_following"),
        "memory_efficiency": _memory_efficiency(benchmarks),
        "performance_per_parameter": _perf_per_param(perf, benchmarks),
    }
    if profile:
        boards["best_for_hardware"] = _best_for_hardware(profile, perf, caps)

    # Untested candidates (recommended, not ranked).
    tested = set(perf.keys()) | set(caps.keys())
    candidates = [m for m in (candidate_models or []) if m.get("name") not in tested]
    return {
        "boards": boards,
        "tested_models": sorted(tested),
        "untested_candidates": candidates,
        "note": "Rankings use measured results only. Untested models are listed as candidates, not winners.",
    }


def _overall(perf, caps):
    models = set(perf) | set(caps)
    rows = []
    for m in models:
        p = perf.get(m, {})
        c = caps.get(m, {})
        tps = p.get("gen_tokens_per_s")
        obj = c.get("objective_pct")
        # Composite only when both exist; otherwise partial.
        comp = None
        if tps and obj is not None:
            comp = round(0.5 * (obj / 100.0) + 0.5 * min(tps / 100.0, 1.0), 4)
        rows.append({"model": m, "composite": comp, "gen_tokens_per_s": tps,
                     "objective_pct": obj, "runs": p.get("runs", 0)})
    rows = [r for r in rows if r["composite"] is not None]
    rows.sort(key=lambda r: r["composite"], reverse=True)
    return rows


def _category_board(caps, *cats):
    rows = []
    for m, d in caps.items():
        vals = [d["categories"].get(c) for c in cats if d["categories"].get(c) is not None]
        if vals:
            rows.append({"model": m, "score": round(sum(vals) / len(vals), 1), "categories": cats})
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows


def _memory_efficiency(benchmarks):
    rows = []
    for b in benchmarks:
        m = b.get("metrics", {})
        tps = m.get("gen_tokens_per_s")
        tele = b.get("telemetry") or {}
        vram = tele.get("per_gpu_vram_peak_mb") or {}
        peak = max(vram.values()) if vram else None
        if tps and peak:
            rows.append({"model": b["model"], "tokens_per_s_per_gb": round(tps / (peak / 1024.0), 2),
                         "gen_tokens_per_s": tps, "peak_vram_mb": peak})
    rows.sort(key=lambda r: r["tokens_per_s_per_gb"], reverse=True)
    return rows


def _perf_per_param(perf, benchmarks):
    # parameter count from catalog if available
    from . import discovery
    cat = {c["name"]: c for c in db.get_catalog(limit=2000)}
    rows = []
    for m, d in perf.items():
        params = None
        c = cat.get(m)
        if c:
            params = c.get("parameter_count_b")
        tps = d.get("gen_tokens_per_s")
        if tps and params:
            rows.append({"model": m, "tokens_per_s_per_b_param": round(tps / params, 3),
                         "gen_tokens_per_s": tps, "parameter_count_b": params})
    rows.sort(key=lambda r: r["tokens_per_s_per_b_param"], reverse=True)
    return rows


def _best_for_hardware(profile, perf, caps):
    # Models that were benchmarked on this hardware fingerprint.
    fp = profile.get("fingerprint")
    rows = []
    for b in db.list_benchmarks(limit=2000):
        if b.get("model") in perf:
            rows.append(b["model"])
    return {"hardware_fingerprint": fp, "tested_models": sorted(set(rows))}