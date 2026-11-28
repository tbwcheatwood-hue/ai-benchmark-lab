"""Model optimization laboratory.

Benchmarks different configurations of the same model (GPU offload levels,
multi-GPU strategies, context sizes, KV cache, flash attention, batch size,
CPU threads, sampling) and identifies the best measured configuration for the
current hardware profile. Never modifies drivers/firmware/global config.
"""
from __future__ import annotations

import itertools
from typing import Optional

from . import benchmark, db


def default_config_grid(profile: dict, quick: bool = False) -> list:
    """Generate a sensible, bounded grid of configs to try."""
    gpu_count = profile.get("gpu_count", 0)
    contexts = [2048, 4096] if quick else [2048, 4096, 8192]
    grids = []
    for ctx in contexts:
        base = {
            "context": ctx,
            "max_tokens": 200,
            "temperature": 0.7,
            "num_thread": profile.get("cpu", {}).get("cores") or 4,
            "profile_name": f"opt-ctx{ctx}",
        }
        grids.append(base)
    # Multi-GPU strategy variants (only if >1 GPU) -- recorded as intent; the
    # backend applies what it supports. We never assume GPUs merge.
    if gpu_count >= 2:
        for strat in ("split", "replicate"):
            g = dict(grids[0])
            g["profile_name"] = f"opt-multi-{strat}"
            g["multi_gpu_strategy"] = strat
            grids.append(g)
    return grids


def _score(metrics: dict) -> float:
    """Composite optimization score: prefer generation speed, penalize errors/timeouts."""
    tps = metrics.get("gen_tokens_per_s")
    if not tps:
        return 0.0
    ttft = metrics.get("ttft_s") or 0.0
    # Score = throughput with a mild TTFT penalty.
    return round(tps / (1.0 + ttft), 4)


def run_optimization(model: str, backend: str, profile: dict,
                     configs: Optional[list] = None, base_url: str = "http://localhost:11434",
                     api_key: str = "", quick: bool = False) -> dict:
    configs = configs or default_config_grid(profile, quick=quick)
    fp = profile.get("fingerprint", "unknown")
    runs = []
    for cfg in configs:
        res = benchmark.run_benchmark(model, backend, cfg, profile, base_url, api_key,
                                      trials=1, do_cold=False)
        m = res["metrics"]
        score = _score(m)
        oid = db.add_optimization({
            "model": model,
            "hardware_fingerprint": fp,
            "config": cfg,
            "metrics": m,
            "score": score,
        })
        runs.append({"id": oid, "config": cfg, "score": score,
                     "gen_tokens_per_s": m.get("gen_tokens_per_s"),
                     "ttft_s": m.get("ttft_s"), "status": res["status"]})
    runs.sort(key=lambda r: r["score"], reverse=True)
    return {
        "model": model,
        "hardware_fingerprint": fp,
        "runs": runs,
        "best": runs[0] if runs else None,
        "note": "Best config selected by measured generation speed with TTFT penalty; "
                "estimated compatibility is separate from these measurements.",
    }


def best_for_model(model: str) -> Optional[dict]:
    rows = db.list_optimizations(model=model, limit=1)
    return rows[0] if rows else None