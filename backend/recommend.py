"""Deterministic, hardware-aware model recommendation engine.

No LLM is used. Recommendations are computed from:
  * actual model size (file size when known, else parameter count x quant width)
  * per-GPU independent VRAM limits (multi-GPU never summed into one fake GPU)
  * KV-cache estimate for the requested context
  * runtime overhead
  * user priority + capability tags inferred from real metadata

Each candidate gets a compatibility class and a human-readable explanation with
supporting evidence. Estimated compatibility is kept strictly separate from
verified benchmark performance.
"""
from __future__ import annotations

import math
from typing import Optional

# Bytes per parameter for common quantization widths (approximate, documented).
BYTES_PER_PARAM = {
    "Q2": 0.35, "Q3": 0.45, "Q4": 0.6, "Q5": 0.7, "Q6": 0.8,
    "Q8": 1.0, "F16": 2.0, "FP16": 2.0, "F32": 4.0, "FP32": 4.0,
    "MXFP4": 0.5, "Q4_K": 0.6, "Q4_K_M": 0.62, "Q4_K_S": 0.58,
    "Q5_K_M": 0.72, "Q6_K": 0.82, "Q8_0": 1.0, "IQ4_XS": 0.55,
}

# Priority -> capability tags that boost a candidate.
PRIORITY_TAGS = {
    "general": ["chat", "instruct", "general"],
    "assistant": ["instruct", "chat", "function", "tool"],
    "coding": ["code", "coder", "coding", "programming"],
    "math": ["math", "reasoning", "cot"],
    "research": ["reasoning", "science", "instruct"],
    "creative": ["creative", "writing", "story", "roleplay"],
    "tool_calling": ["function", "tool", "fc", "agent"],
    "agentic": ["agent", "function", "tool", "react"],
    "long_context": ["long", "context", "128k", "256k"],
    "speed": [],  # handled via size/speed estimate
    "intelligence": ["reasoning", "instruct", "large"],
}

CLASS_ORDER = [
    "full_gpu", "multi_gpu", "hybrid", "cpu", "insufficient", "unknown",
]

CLASS_LABEL = {
    "full_gpu": "Full GPU compatible",
    "multi_gpu": "Multi-GPU compatible",
    "hybrid": "Hybrid CPU/GPU compatible",
    "cpu": "CPU compatible",
    "insufficient": "Insufficient resources",
    "unknown": "Compatibility unknown",
}


def quant_bytes_per_param(quant: Optional[str]) -> float:
    if not quant:
        return 0.6
    q = quant.upper()
    for key, val in BYTES_PER_PARAM.items():
        if key.upper() in q:
            return val
    return 0.6


def estimate_weights_bytes(model: dict) -> Optional[float]:
    """Best real estimate of on-disk weight size in bytes."""
    if model.get("size_bytes"):
        return float(model["size_bytes"])
    if model.get("total_size_bytes"):
        return float(model["total_size_bytes"])
    params = model.get("parameter_count_b")
    if params:
        return params * 1e9 * quant_bytes_per_param(model.get("quantization"))
    return None


def estimate_kv_bytes(model: dict, context: int) -> Optional[float]:
    """Heuristic KV-cache estimate. Marked as estimate; real config unknown.

    Approximates KV per token as a fraction of parameter count, scaled by
    context. Conservative (over-estimates) to avoid false 'fits' claims.
    """
    params = model.get("parameter_count_b")
    if not params:
        return None
    # ~0.9 KB per billion params per 1k tokens (order-of-magnitude heuristic).
    per_token_kb = params * 0.9
    return per_token_kb * 1024 * (context / 1024.0)


def estimate_total_bytes(model: dict, context: int, overhead_frac: float = 0.12) -> Optional[float]:
    w = estimate_weights_bytes(model)
    if w is None:
        return None
    kv = estimate_kv_bytes(model, context) or 0.0
    overhead = w * overhead_frac + 300 * 1024 * 1024  # runtime + CUDA context
    return w + kv + overhead


def classify(model: dict, profile: dict, context: int) -> dict:
    """Return compatibility classification with evidence."""
    total = estimate_total_bytes(model, context)
    gpus = [g for g in profile.get("gpu", []) if g.get("vendor") == "NVIDIA" and g.get("vram_total_mb")]
    ram_avail = profile.get("ram", {}).get("available_bytes") or 0

    if total is None:
        return {
            "class": "unknown",
            "label": CLASS_LABEL["unknown"],
            "estimated_bytes": None,
            "reason": "Model size/parameters unknown; cannot estimate memory fit.",
            "evidence": {},
        }

    gb = total / 1e9
    # Sort GPUs by free VRAM descending; each is an independent limit.
    gpu_free = sorted([g["vram_free_mb"] * 1024 * 1024 for g in gpus], reverse=True)
    single_max = gpu_free[0] if gpu_free else 0
    sum_free = sum(gpu_free)

    evidence = {
        "estimated_total_gb": round(gb, 2),
        "weights_gb": round((estimate_weights_bytes(model) or 0) / 1e9, 2),
        "kv_cache_gb_estimate": round((estimate_kv_bytes(model, context) or 0) / 1e9, 3),
        "context": context,
        "largest_gpu_free_gb": round(single_max / 1e9, 2),
        "sum_gpu_free_gb": round(sum_free / 1e9, 2),
        "ram_available_gb": round(ram_avail / 1e9, 2),
        "gpu_count": len(gpus),
    }

    if gpu_free and total <= single_max:
        return {"class": "full_gpu", "label": CLASS_LABEL["full_gpu"],
                "estimated_bytes": total, "reason": "Fits entirely in a single GPU's free VRAM.",
                "evidence": evidence}
    if len(gpu_free) >= 2 and total <= sum_free:
        return {"class": "multi_gpu", "label": CLASS_LABEL["multi_gpu"],
                "estimated_bytes": total,
                "reason": "Does not fit one GPU but fits when split across multiple independent GPUs.",
                "evidence": evidence}
    if gpu_free and total <= (single_max + ram_avail):
        return {"class": "hybrid", "label": CLASS_LABEL["hybrid"],
                "estimated_bytes": total,
                "reason": "Requires GPU offload plus CPU memory (hybrid placement).",
                "evidence": evidence}
    if total <= ram_avail:
        return {"class": "cpu", "label": CLASS_LABEL["cpu"],
                "estimated_bytes": total,
                "reason": "Fits in system RAM; will run on CPU (slower).",
                "evidence": evidence}
    return {"class": "insufficient", "label": CLASS_LABEL["insufficient"],
            "estimated_bytes": total,
            "reason": "Estimated memory exceeds available VRAM and RAM.",
            "evidence": evidence}


def _tag_score(model: dict, priority: str) -> float:
    tags = " ".join((model.get("tags") or []) + [model.get("name", ""),
                      model.get("family", "") or ""]).lower()
    wanted = PRIORITY_TAGS.get(priority, [])
    score = 0.0
    for w in wanted:
        if w in tags:
            score += 1.0
    return score


def _speed_estimate(model: dict, cls: str) -> float:
    """Rough relative speed score (higher = faster). Not a measurement."""
    size = estimate_weights_bytes(model) or 0
    params = model.get("parameter_count_b") or (size / 1e9 / 0.6)
    base = 1000.0 / (params + 1.0)  # smaller is faster
    mult = {"full_gpu": 1.0, "multi_gpu": 0.85, "hybrid": 0.4, "cpu": 0.15,
            "insufficient": 0.0, "unknown": 0.3}.get(cls, 0.3)
    return base * mult


def recommend(models: list, profile: dict, priority: str = "general",
              context: int = 8192, limit: int = 8, exclude: Optional[list] = None) -> list:
    """Produce a diverse, ranked list of candidates for the given priority."""
    exclude = set(exclude or [])
    scored = []
    for m in models:
        if m.get("name") in exclude:
            continue
        cls = classify(m, profile, context)
        # Skip clearly unusable unless nothing else; keep insufficient at low rank.
        tag = _tag_score(m, priority)
        speed = _speed_estimate(m, cls["class"])
        # Intelligence proxy: prefer larger models modestly, but bounded.
        params = m.get("parameter_count_b") or 0
        intel = math.log2(params + 1) if params else 0.0

        if priority == "speed":
            rank = speed * 2.0 + tag
        elif priority == "intelligence":
            rank = intel * 1.5 + tag + (1.0 if cls["class"] in ("full_gpu", "multi_gpu") else 0)
        else:
            rank = tag * 2.0 + speed + intel * 0.3
            if cls["class"] == "insufficient":
                rank -= 5.0
            elif cls["class"] == "unknown":
                rank -= 1.0

        scored.append({
            "model": m,
            "classification": cls,
            "rank_score": round(rank, 3),
            "priority": priority,
            "estimated_speed_score": round(speed, 3),
            "explanation": _explain(m, cls, priority, tag),
        })

    scored.sort(key=lambda x: x["rank_score"], reverse=True)

    # Diversity: avoid recommending many near-identical variants of same base.
    out, seen_bases = [], {}
    for s in scored:
        base = s["model"].get("base_model") or s["model"].get("name", "").split(":")[0]
        base = base.lower()
        if seen_bases.get(base, 0) >= 2:
            continue
        seen_bases[base] = seen_bases.get(base, 0) + 1
        out.append(s)
        if len(out) >= limit:
            break
    return out


def _explain(model: dict, cls: dict, priority: str, tag: float) -> str:
    name = model.get("name")
    parts = [f"{name}: {cls['label']}. {cls['reason']}"]
    ev = cls["evidence"]
    if ev.get("estimated_total_gb") is not None:
        parts.append(f"Estimated need ~{ev['estimated_total_gb']} GB "
                     f"(weights {ev['weights_gb']} GB + KV ~{ev['kv_cache_gb_estimate']} GB @ {ev['context']} ctx).")
    if ev.get("gpu_count", 0) >= 2:
        parts.append(f"Largest GPU free {ev['largest_gpu_free_gb']} GB; "
                     f"combined {ev['sum_gpu_free_gb']} GB across {ev['gpu_count']} GPUs.")
    if tag > 0:
        parts.append(f"Matches '{priority}' priority based on metadata tags.")
    parts.append("Compatibility is estimated, not a verified benchmark result.")
    return " ".join(parts)