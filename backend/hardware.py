"""Hardware detection.

Detects CPU, RAM, every GPU (multi-GPU aware), per-GPU VRAM capacity and
availability, inference runtimes (CUDA/ROCm/Vulkan/CPU), storage and supported
inference runtimes. Uses nvidia-smi, /proc, /sys and stdlib only.

Multi-GPU is treated as independent devices: each GPU has its own memory limit.
Model splitting / CPU offload / KV-cache placement is *estimated* elsewhere
(recommend.py) using these per-device limits -- never by summing VRAM into one
fake GPU.
"""
from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from .config import DATA_DIR

log = logging.getLogger(__name__)


def _run(cmd, timeout=8):
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return out.stdout
    except Exception as e:  # noqa: BLE001
        log.debug("hardware probe command failed %s: %s", cmd, e)
        return ""


# ------------------------------- CPU ------------------------------------- #
def detect_cpu() -> dict:
    info = {
        "model": platform.processor() or "unknown",
        "architecture": platform.machine(),
        "cores": None,
        "threads": None,
        "sockets": 1,
    }
    try:
        info["cores"] = os.cpu_count()
    except Exception as e:  # noqa: BLE001
        log.debug("hardware probe: %s", e)
        pass
    # Prefer /proc/cpuinfo for a human model name on Linux.
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(errors="ignore")
        for line in cpuinfo.splitlines():
            if line.lower().startswith("model name") and info["model"] in ("", "unknown", None):
                info["model"] = line.split(":", 1)[1].strip()
                break
        # count physical cores / threads
        phys = {}
        cur_phys = None
        threads = 0
        for line in cpuinfo.splitlines():
            if line.startswith("processor"):
                threads += 1
            if line.lower().startswith("physical id"):
                pid = line.split(":", 1)[1].strip()
                cur_phys = pid
                phys.setdefault(pid, set())
            if line.lower().startswith("core id") and cur_phys is not None:
                phys[cur_phys].add(line.split(":", 1)[1].strip())
        if threads:
            info["threads"] = threads
        if phys:
            info["cores"] = sum(len(v) for v in phys.values())
            info["sockets"] = len(phys)
    except Exception as e:  # noqa: BLE001
        log.debug("hardware probe: %s", e)
        pass
    # Fallbacks
    if not info["threads"]:
        info["threads"] = info["cores"]
    return info


# ------------------------------- RAM ------------------------------------- #
def detect_ram() -> dict:
    total = available = None
    try:
        mem = Path("/proc/meminfo").read_text(errors="ignore")
        vals = {}
        for line in mem.splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                key = parts[0].strip()
                num = parts[1].strip().split()[0]
                try:
                    vals[key] = int(num) * 1024  # kB -> bytes
                except Exception as e:  # noqa: BLE001
                    log.debug("hardware probe: %s", e)
                    pass
        total = vals.get("MemTotal")
        available = vals.get("MemAvailable")
    except Exception as e:  # noqa: BLE001
        log.debug("hardware probe: %s", e)
        pass
    if total is None:
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except Exception as e:  # noqa: BLE001
            log.debug("hardware probe: %s", e)
            total = 0
    return {
        "total_bytes": total,
        "available_bytes": available if available is not None else total,
        "total_gb": round((total or 0) / 1e9, 2),
        "available_gb": round((available or total or 0) / 1e9, 2),
    }


# ------------------------------- GPU ------------------------------------- #
def _nvidia_gpus() -> list:
    gpus = []
    # Use nvidia-smi query for per-GPU independent limits.
    q = _run([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,temperature.gpu,"
        "power.draw,power.limit,utilization.gpu,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    if not q.strip():
        return gpus
    for line in q.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 11:
            continue
        try:
            idx = int(parts[0])
        except Exception as e:  # noqa: BLE001
            log.debug("hardware probe: %s", e)
            idx = len(gpus)
        gpus.append({
            "index": idx,
            "vendor": "NVIDIA",
            "name": parts[1],
            "vram_total_mb": _num(parts[2]),
            "vram_used_mb": _num(parts[3]),
            "vram_free_mb": _num(parts[4]),
            "temperature_c": _num(parts[5]),
            "power_draw_w": _num(parts[6]),
            "power_limit_w": _num(parts[7]),
            "utilization_pct": _num(parts[8]),
            "driver_version": parts[9],
            "compute_cap": parts[10],
            "cuda": True,
        })
    return gpus


def _amd_gpus() -> list:
    gpus = []
    # rocm-smi may not exist; fall back to sysfs.
    out = _run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--csv"])
    if out.strip():
        # best-effort parse is complex; rely on sysfs below
        pass
    sysfs = Path("/sys/class/drm")
    if sysfs.exists():
        for card in sorted(sysfs.glob("card[0-9]*")):
            try:
                vendor = (card / "device/vendor").read_text().strip()
            except Exception as e:  # noqa: BLE001
                log.debug("hardware probe: %s", e)
                continue
            if vendor == "0x1002":  # AMD
                name = "AMD GPU"
                try:
                    name = (card / "device/uevent").read_text()
                except Exception as e:  # noqa: BLE001
                    log.debug("hardware probe: %s", e)
                    pass
                gpus.append({
                    "index": len(gpus),
                    "vendor": "AMD",
                    "name": "AMD Radeon (ROCm)",
                    "vram_total_mb": None,
                    "vram_used_mb": None,
                    "vram_free_mb": None,
                    "rocm": True,
                    "integrated": True,
                    "shared_memory": True,
                    "note": "Integrated GPU: uses shared system memory, no dedicated VRAM.",
                })
    return gpus


def _vulkan_gpus() -> list:
    gpus = []
    out = _run(["vulkaninfo", "--summary"])
    if "GPU" in out:
        # Count devices heuristically.
        count = out.count("GPU id")
        for i in range(max(count, 1)):
            gpus.append({"index": i, "vendor": "Vulkan", "name": "Vulkan device", "vulkan": True})
    return gpus


def detect_gpus() -> list:
    # Enumerate ALL installed GPUs. NVIDIA and AMD devices are independent and
    # are both reported (e.g. discrete RTX cards + an integrated Radeon iGPU).
    gpus = _nvidia_gpus()
    gpus.extend(_amd_gpus())
    if not gpus and shutil.which("vulkaninfo"):
        gpus = _vulkan_gpus()
    # De-duplicate by (vendor, index) while preserving order.
    seen, out = set(), []
    for g in gpus:
        key = (g.get("vendor"), g.get("index"))
        if key in seen:
            continue
        seen.add(key)
        out.append(g)
    # Re-index sequentially for stable display.
    for i, g in enumerate(out):
        g["index"] = i
    return out


def gpu_capabilities() -> dict:
    caps = {
        "cuda": False,
        "rocm": False,
        "vulkan": bool(shutil.which("vulkaninfo")),
        "cpu": True,
    }
    if shutil.which("nvidia-smi"):
        caps["cuda"] = True
    if shutil.which("rocm-smi") or Path("/sys/class/kfd").exists():
        caps["rocm"] = True
    return caps


# ----------------------------- storage ----------------------------------- #
def detect_storage() -> dict:
    usage = shutil.disk_usage(str(DATA_DIR if DATA_DIR.exists() else Path.home()))
    return {
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "total_gb": round(usage.total / 1e9, 2),
        "free_gb": round(usage.free / 1e9, 2),
        "model_storage_path": str(DATA_DIR / "models"),
    }


# ----------------------------- runtimes ---------------------------------- #
def detect_runtimes() -> list:
    runtimes = []
    if shutil.which("ollama"):
        runtimes.append({"name": "ollama", "available": True, "type": "managed"})
    if shutil.which("llama-server") or shutil.which("llama-cli"):
        runtimes.append({"name": "llama.cpp", "available": True, "type": "openai_compatible"})
    # LM Studio / OpenAI-compatible are configurable, detected via probe elsewhere.
    runtimes.append({"name": "openai_compatible", "available": True, "type": "configurable"})
    runtimes.append({"name": "cpu", "available": True, "type": "builtin"})
    return runtimes


# --------------------------- fingerprint --------------------------------- #
def fingerprint(profile: dict) -> str:
    """Stable fingerprint of the hardware that affects benchmark comparability."""
    cpu = profile.get("cpu", {})
    gpus = profile.get("gpu", [])
    parts = [
        cpu.get("model", ""),
        str(cpu.get("cores", "")),
        str(profile.get("ram", {}).get("total_gb", "")),
    ]
    for g in sorted(gpus, key=lambda x: x.get("index", 0)):
        parts.append(f"{g.get('vendor')}:{g.get('name')}:{g.get('vram_total_mb')}")
    return "sha1:" + __import__("hashlib").sha1("|".join(parts).encode()).hexdigest()[:16]


def detect_all() -> dict:
    cpu = detect_cpu()
    ram = detect_ram()
    gpus = detect_gpus()
    profile = {
        "cpu": cpu,
        "ram": ram,
        "gpu": gpus,
        "gpu_count": len(gpus),
        "capabilities": gpu_capabilities(),
        "storage": detect_storage(),
        "runtimes": detect_runtimes(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "detected_at": __import__("time").time(),
    }
    profile["fingerprint"] = fingerprint(profile)
    return profile


def save_profile(profile: dict) -> dict:
    from . import db
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "hardware_profile.json").write_text(
        json.dumps(profile, indent=2, default=str), encoding="utf-8"
    )
    db.save_hardware_profile(profile["fingerprint"], profile)
    return profile


def _num(s):
    try:
        return float(s)
    except Exception as e:  # noqa: BLE001
        log.debug("hardware probe: %s", e)
        return None