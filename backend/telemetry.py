"""Live telemetry: per-GPU independent monitoring plus CPU/RAM.

Each GPU is sampled independently -- multi-GPU setups never get merged into a
single fake device. Unsupported metrics are reported as None (unavailable),
never fabricated.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path

# Per-thread previous /proc/stat snapshot so concurrent samplers never clobber
# each other's delta baseline.
_tls = threading.local()


def _run(cmd, timeout=5):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return out.stdout
    except Exception:
        return ""


def sample_cpu() -> dict:
    """CPU utilization since last call (delta of /proc/stat)."""
    try:
        parts = Path("/proc/stat").read_text().splitlines()[0].split()
        vals = [int(x) for x in parts[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        prev = getattr(_tls, "prev", None)
        _tls.prev = (idle, total)
        if prev:
            di = idle - prev[0]
            dt = total - prev[1]
            util = 100.0 * (1 - di / dt) if dt > 0 else None
        else:
            util = None
        return {"utilization_pct": round(util, 1) if util is not None else None}
    except Exception:
        return {"utilization_pct": None}


def sample_ram() -> dict:
    try:
        vals = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            p = line.split(":")
            if len(p) == 2:
                try:
                    vals[p[0].strip()] = int(p[1].strip().split()[0]) * 1024
                except Exception:
                    pass
        total = vals.get("MemTotal", 0)
        avail = vals.get("MemAvailable", total)
        used = total - avail
        return {
            "total_bytes": total,
            "used_bytes": used,
            "available_bytes": avail,
            "used_pct": round(100 * used / total, 1) if total else None,
        }
    except Exception:
        return {}


def sample_gpus() -> list:
    """Per-GPU independent sample. Returns [] if nvidia-smi unavailable."""
    q = _run([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,temperature.gpu,"
        "power.draw,power.limit,utilization.gpu,utilization.memory",
        "--format=csv,noheader,nounits",
    ])
    out = []
    if not q.strip():
        return out
    for line in q.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 10:
            continue
        def n(i):
            try:
                return float(p[i])
            except Exception:
                return None
        out.append({
            "index": int(n(0)) if n(0) is not None else len(out),
            "name": p[1],
            "vram_total_mb": n(2),
            "vram_used_mb": n(3),
            "vram_free_mb": n(4),
            "temperature_c": n(5),
            "power_draw_w": n(6),
            "power_limit_w": n(7),
            "utilization_pct": n(8),
            "mem_utilization_pct": n(9),
        })
    return out


def sample_all() -> dict:
    return {
        "timestamp": time.time(),
        "cpu": sample_cpu(),
        "ram": sample_ram(),
        "gpus": sample_gpus(),
    }


def reset() -> None:
    if hasattr(_tls, "prev"):
        del _tls.prev