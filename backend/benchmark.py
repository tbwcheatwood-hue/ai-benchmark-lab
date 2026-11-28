"""Real inference benchmarking with streaming and live telemetry.

Measures (all from actual requests / timestamps):
  * cold & warm load time
  * time to first token (TTFT)
  * prompt processing speed (tokens/s)
  * generation speed (tokens/s) -- never confused with total throughput
  * total response duration
  * peak system RAM, peak per-GPU VRAM (each GPU independently)
  * CPU/GPU utilization, GPU temperature, power where supported
  * context handling, errors, timeouts, allocation failures

Unsupported measurements are reported as None (unavailable), never fabricated.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Iterator, Optional

from . import telemetry

USER_AGENT = "AI-Benchmark-Lab/1.0"


class BackendError(Exception):
    pass


def _post_json(url: str, payload: dict, headers: Optional[dict] = None,
               timeout: float = 600.0):
    data = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    hdrs.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    return urllib.request.urlopen(req, timeout=timeout)


# --------------------------- streaming clients --------------------------- #
def stream_ollama(model: str, prompt: str, config: dict, base_url: str = "http://localhost:11434",
                  keep_alive: Optional[str] = None) -> Iterator[dict]:
    """Yield {'token': str, 'ts': float, 'done': bool, 'meta': dict}."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": config.get("temperature", 0.7),
            "top_p": config.get("top_p", 0.9),
            "num_predict": config.get("max_tokens", 256),
            "num_ctx": config.get("context", 4096),
            "num_thread": config.get("num_thread"),
        },
    }
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    resp = _post_json(f"{base_url}/api/generate", payload, timeout=config.get("timeout", 600))
    for raw in resp:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if obj.get("error"):
            raise BackendError(obj["error"])
        # Reasoning models stream into "thinking"; normal models into "response".
        token = obj.get("response", "") or ""
        thinking = obj.get("thinking", "") or ""
        yield {
            "token": token or thinking,
            "thinking": thinking,
            "ts": time.perf_counter(),
            "done": bool(obj.get("done")),
            "meta": obj,
        }
        if obj.get("done"):
            break


def stream_openai(model: str, prompt: str, config: dict, base_url: str,
                  api_key: str = "") -> Iterator[dict]:
    """Yield tokens from an OpenAI-compatible SSE chat endpoint."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "temperature": config.get("temperature", 0.7),
        "top_p": config.get("top_p", 0.9),
        "max_tokens": config.get("max_tokens", 256),
        "stream_options": {"include_usage": True},
    }
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    resp = _post_json(url, payload, headers=headers, timeout=config.get("timeout", 600))
    usage = {}
    for raw in resp:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            break
        try:
            obj = json.loads(data)
        except Exception:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta", {}) or {}
        tok = delta.get("content") or ""
        yield {"token": tok, "ts": time.perf_counter(), "done": False, "meta": obj}
    yield {"token": "", "ts": time.perf_counter(), "done": True, "meta": {"usage": usage}}


def unload_ollama(model: str, base_url: str = "http://localhost:11434") -> bool:
    try:
        payload = {"model": model, "keep_alive": 0, "prompt": ""}
        req = urllib.request.Request(f"{base_url}/api/generate",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(req, timeout=30).read()
        return True
    except Exception:
        return False


# --------------------------- telemetry sampler --------------------------- #
class _Sampler(threading.Thread):
    def __init__(self, interval: float = 0.2):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()

    def run(self):
        telemetry.reset()
        while not self._stop.is_set():
            s = telemetry.sample_all()
            self.samples.append(s)
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()


def _peaks(samples: list) -> dict:
    ram_peak = 0
    cpu_utils = []
    per_gpu_vram = {}
    per_gpu_util = {}
    temps = {}
    power = {}
    for s in samples:
        ram_peak = max(ram_peak, s.get("ram", {}).get("used_bytes") or 0)
        c = s.get("cpu", {}).get("utilization_pct")
        if c is not None:
            cpu_utils.append(c)
        for g in s.get("gpus", []):
            i = g["index"]
            per_gpu_vram[i] = max(per_gpu_vram.get(i, 0), g.get("vram_used_mb") or 0)
            u = g.get("utilization_pct")
            if u is not None:
                per_gpu_util.setdefault(i, []).append(u)
            t = g.get("temperature_c")
            if t is not None:
                temps[i] = max(temps.get(i, 0), t)
            p = g.get("power_draw_w")
            if p is not None:
                power[i] = max(power.get(i, 0), p)
    return {
        "ram_peak_bytes": ram_peak,
        "cpu_util_avg": round(sum(cpu_utils) / len(cpu_utils), 1) if cpu_utils else None,
        "cpu_util_peak": round(max(cpu_utils), 1) if cpu_utils else None,
        "per_gpu_vram_peak_mb": per_gpu_vram,
        "per_gpu_util_avg": {i: round(sum(v) / len(v), 1) for i, v in per_gpu_util.items()},
        "per_gpu_temp_peak_c": temps,
        "per_gpu_power_peak_w": power,
        "vram_scope": "per_gpu_device_total",
        "vram_note": "Peak VRAM is total device memory used (all processes), not per-process.",
        "samples": len(samples),
    }


# ------------------------------ one run ---------------------------------- #
def _run_once(model, backend, config, base_url, api_key, keep_alive, control=None):
    sampler = _Sampler(interval=config.get("telemetry_interval", 0.2))
    if backend == "ollama":
        gen = stream_ollama(model, config["prompt"], config, base_url, keep_alive)
    else:
        gen = stream_openai(model, config["prompt"], config, base_url, api_key)

    sampler.start()
    t_start = time.perf_counter()
    first_token_ts = None
    tokens = []
    text = []
    last_meta = {}
    prompt_eval_tokens = None
    prompt_eval_dur = None
    load_dur = None
    error = None
    try:
        for ev in gen:
            if control is not None:
                control()  # raises JobCancelled to abort mid-inference
            if first_token_ts is None and ev["token"]:
                first_token_ts = ev["ts"]
            if ev["token"]:
                tokens.append(ev["ts"])
                text.append(ev["token"])
            m = ev.get("meta") or {}
            if m.get("prompt_eval_count") is not None:
                prompt_eval_tokens = m["prompt_eval_count"]
            if m.get("prompt_eval_duration") is not None:
                prompt_eval_dur = m["prompt_eval_duration"] / 1e9
            if m.get("load_duration") is not None:
                load_dur = m["load_duration"] / 1e9
            if m.get("usage"):
                u = m["usage"]
                prompt_eval_tokens = u.get("prompt_tokens", prompt_eval_tokens)
            last_meta = m
            if ev["done"]:
                break
    except urllib.error.HTTPError as e:
        error = f"HTTP {e.code}: {e.read()[:300]!r}"
    except BackendError as e:
        error = str(e)
    except Exception as e:  # noqa: BLE001
        # Propagate cancellation so the job/queue can abort promptly.
        if e.__class__.__name__ == "JobCancelled":
            raise
        error = f"{type(e).__name__}: {e}"
    finally:
        sampler.stop()
        sampler.join(timeout=2)

    t_end = time.perf_counter()
    total_s = t_end - t_start
    ttft_s = (first_token_ts - t_start) if first_token_ts else None
    gen_s = (tokens[-1] - first_token_ts) if (first_token_ts and len(tokens) > 1) else None

    # Prefer an authoritative token count from the backend when available
    # (OpenAI usage.completion_tokens, Ollama eval_count). Chunk count is a
    # fallback only, because OpenAI-compatible deltas may pack multiple tokens.
    backend_eval = last_meta.get("eval_count")
    usage_completion = (last_meta.get("usage") or {}).get("completion_tokens")
    if usage_completion:
        gen_tokens = usage_completion
    elif backend_eval:
        gen_tokens = backend_eval
    else:
        gen_tokens = len(tokens)

    # Generation speed from real chunk timestamps; if we have an authoritative
    # token count but no chunk timing, fall back to backend eval_duration.
    tps = (gen_tokens / gen_s) if gen_s and gen_s > 0 else None
    if tps is None and backend_eval:
        ed = last_meta.get("eval_duration")
        if ed and ed > 0:
            gen_s = ed / 1e9
            tps = backend_eval / gen_s

    # Prompt processing speed from backend meta when available.
    pps = (prompt_eval_tokens / prompt_eval_dur) if (prompt_eval_tokens and prompt_eval_dur) else None

    return {
        "text": "".join(text),
        "error": error,
        "metrics": {
            "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
            "load_time_s": round(load_dur, 4) if load_dur is not None else None,
            "prompt_eval_tokens": prompt_eval_tokens,
            "prompt_eval_s": round(prompt_eval_dur, 4) if prompt_eval_dur is not None else None,
            "prompt_tokens_per_s": round(pps, 2) if pps else None,
            "gen_tokens": gen_tokens,
            "gen_s": round(gen_s, 4) if gen_s is not None else None,
            "gen_tokens_per_s": round(tps, 2) if tps else None,
            "total_duration_s": round(total_s, 4),
            "throughput_total_tokens_per_s": round((gen_tokens + (prompt_eval_tokens or 0)) / total_s, 2) if total_s > 0 else None,
            "backend_meta": {k: last_meta.get(k) for k in
                             ("eval_count", "eval_duration", "prompt_eval_count",
                              "prompt_eval_duration", "load_duration", "total_duration")},
        },
        "telemetry": _peaks(sampler.samples),
    }


def run_benchmark(model: str, backend: str, config: dict, profile: dict,
                  base_url: str = "http://localhost:11434", api_key: str = "",
                  trials: int = 2, do_cold: bool = True, control=None) -> dict:
    """Run a full perf benchmark: optional cold run + warm trials.

    `control` is an optional zero-arg callable invoked between stream chunks; if
    it raises (e.g. JobCancelled) the run aborts promptly. Returns metrics
    aggregated across trials with cold/warm separation.
    """
    cfg = dict(config)
    cfg.setdefault("prompt", "Write a single short paragraph about the ocean.")
    cfg.setdefault("max_tokens", 200)
    cfg.setdefault("context", 4096)
    cfg.setdefault("timeout", 600)

    cold = None
    if do_cold and backend == "ollama":
        unload_ollama(model, base_url)
        time.sleep(0.5)
        cold = _run_once(model, backend, cfg, base_url, api_key, keep_alive="5m", control=control)

    warm_runs = []
    for _ in range(max(1, trials)):
        if control is not None:
            control()
        warm_runs.append(_run_once(model, backend, cfg, base_url, api_key, keep_alive="5m", control=control))

    def agg(key):
        vals = [r["metrics"][key] for r in warm_runs if r["metrics"].get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    # Merge telemetry peaks across warm runs (max).
    merged_tele = {"per_gpu_vram_peak_mb": {}, "per_gpu_util_avg": {},
                   "per_gpu_temp_peak_c": {}, "per_gpu_power_peak_w": {},
                   "ram_peak_bytes": 0, "cpu_util_peak": None, "cpu_util_avg": None,
                   "vram_scope": "per_gpu_device_total",
                   "vram_note": "Peak VRAM is total device memory used (all processes), not per-process."}
    for r in warm_runs:
        t = r["telemetry"]
        merged_tele["ram_peak_bytes"] = max(merged_tele["ram_peak_bytes"], t["ram_peak_bytes"] or 0)
        for i, v in t["per_gpu_vram_peak_mb"].items():
            merged_tele["per_gpu_vram_peak_mb"][i] = max(merged_tele["per_gpu_vram_peak_mb"].get(i, 0), v)
        for i, v in t["per_gpu_temp_peak_c"].items():
            merged_tele["per_gpu_temp_peak_c"][i] = max(merged_tele["per_gpu_temp_peak_c"].get(i, 0), v)
        for i, v in t["per_gpu_power_peak_w"].items():
            merged_tele["per_gpu_power_peak_w"][i] = max(merged_tele["per_gpu_power_peak_w"].get(i, 0), v)
        if t["cpu_util_peak"] is not None:
            merged_tele["cpu_util_peak"] = max(merged_tele["cpu_util_peak"] or 0, t["cpu_util_peak"])

    errors = [r["error"] for r in warm_runs if r["error"]]
    if cold and cold["error"]:
        errors.insert(0, "cold: " + cold["error"])

    metrics = {
        "ttft_s": agg("ttft_s"),
        "load_time_s": cold["metrics"]["load_time_s"] if cold else None,
        "prompt_eval_tokens": warm_runs[0]["metrics"]["prompt_eval_tokens"],
        "prompt_tokens_per_s": agg("prompt_tokens_per_s"),
        "gen_tokens": warm_runs[0]["metrics"]["gen_tokens"],
        "gen_tokens_per_s": agg("gen_tokens_per_s"),
        "total_duration_s": agg("total_duration_s"),
        "throughput_total_tokens_per_s": agg("throughput_total_tokens_per_s"),
        "trials": len(warm_runs),
        "cold_ttft_s": cold["metrics"]["ttft_s"] if cold else None,
        "cold_total_s": cold["metrics"]["total_duration_s"] if cold else None,
        "warm_ttft_s": agg("ttft_s"),
        "errors": errors,
        "backend_meta": warm_runs[0]["metrics"]["backend_meta"],
        "sample_text": warm_runs[0]["text"][:500],
    }
    return {
        "model": model,
        "backend": backend,
        "profile": cfg.get("profile_name", "custom"),
        "metrics": metrics,
        "telemetry": merged_tele,
        "status": "error" if errors and not metrics["gen_tokens"] else ("partial" if errors else "complete"),
        "error": "; ".join(errors) if errors else None,
    }