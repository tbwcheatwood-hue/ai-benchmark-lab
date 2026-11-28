"""Background job + multi-model queue manager.

Supports cancellation, pause/resume, failure recovery and repeated trials.
Long-running work (benchmarks, capability suites, queues, optimization) runs in
daemon threads tracked here so the HTTP layer stays responsive. Each job has a
unique id and a control state.
"""
from __future__ import annotations

import threading
import time
import traceback
from typing import Callable, Optional

from . import db


class Job:
    def __init__(self, jid: str, kind: str, label: str):
        self.id = jid
        self.kind = kind
        self.label = label
        self.status = "running"  # running|paused|completed|failed|cancelled
        self.progress = 0.0
        self.current = None
        self.log: list = []
        self.result = None
        self.error = None
        self._cancel = threading.Event()
        self._resume = threading.Event()
        self._resume.set()
        self.thread: Optional[threading.Thread] = None

    def cancel(self):
        self._cancel.set()
        self._resume.set()

    def pause(self):
        if self.status == "running":
            self._resume.clear()
            self.status = "paused"

    def resume(self):
        if self.status == "paused":
            self._resume.set()
            self.status = "running"

    def check(self):
        if self._cancel.is_set():
            raise JobCancelled()
        while not self._resume.is_set():
            if self._cancel.is_set():
                raise JobCancelled()
            time.sleep(0.1)

    def logline(self, msg: str):
        self.log.append({"t": time.time(), "msg": msg})
        if len(self.log) > 500:
            self.log = self.log[-500:]

    def to_dict(self):
        return {
            "id": self.id, "kind": self.kind, "label": self.label,
            "status": self.status, "progress": round(self.progress, 3),
            "current": self.current, "log": self.log[-50:],
            "error": self.error,
            "result": self.result if self.status in ("completed", "failed") else None,
        }


class JobCancelled(Exception):
    pass


class JobManager:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(self._max_workers())

    @staticmethod
    def _max_workers() -> int:
        try:
            from .config import settings
            return max(1, int(settings.get("max_workers", 1)))
        except Exception:
            return 1

    def _prune(self):
        """Drop old finished jobs so the registry cannot grow unbounded."""
        done = [j for j in self._jobs.values()
                if j.status in ("completed", "failed", "cancelled")]
        if len(done) <= 50:
            return
        done.sort(key=lambda j: getattr(j, "_created", 0))
        for j in done[:-50]:
            self._jobs.pop(j.id, None)

    def submit(self, kind: str, label: str, fn: Callable[[Job], None]) -> Job:
        import uuid
        jid = uuid.uuid4().hex
        job = Job(jid, kind, label)
        job._created = time.time()
        with self._lock:
            self._prune()
            self._jobs[jid] = job

        def runner():
            # Enforce max concurrent jobs; queued jobs wait here (status stays
            # "running" but no GPU/CPU work starts until a slot is free).
            with self._slots:
                if job._cancel.is_set():
                    job.status = "cancelled"
                    return
                try:
                    fn(job)
                    if job.status not in ("cancelled",):
                        job.status = "completed"
                        job.progress = 1.0
                except JobCancelled:
                    job.status = "cancelled"
                    job.logline("cancelled")
                except Exception as e:  # noqa: BLE001
                    job.status = "failed"
                    job.error = f"{type(e).__name__}: {e}"
                    job.logline("error: " + job.error)
                    job.logline(traceback.format_exc()[-500:])
        job.thread = threading.Thread(target=runner, daemon=True)
        job.thread.start()
        return job

    def get(self, jid: str) -> Optional[Job]:
        return self._jobs.get(jid)

    def list(self) -> list:
        return [j.to_dict() for j in self._jobs.values()]

    def cancel(self, jid: str) -> bool:
        j = self._jobs.get(jid)
        if j:
            j.cancel()
            return True
        return False

    def pause(self, jid: str) -> bool:
        j = self._jobs.get(jid)
        if j:
            j.pause()
            return True
        return False

    def resume(self, jid: str) -> bool:
        j = self._jobs.get(jid)
        if j:
            j.resume()
            return True
        return False


manager = JobManager()


# ----------------------- queue execution logic --------------------------- #
def run_queue_job(job: Job, queue_id: str, spec: dict, profile: dict):
    """Execute a multi-model benchmark queue with control + recovery."""
    from . import benchmark, capabilities
    models = spec.get("models", [])
    backend = spec.get("backend", "ollama")
    base_url = spec.get("base_url", "http://localhost:11434")
    api_key = spec.get("api_key", "")
    mode = spec.get("mode", "standard")
    config = spec.get("config", {})
    run_cap = spec.get("capabilities", False)
    trials = spec.get("trials", 2)
    run_group = queue_id

    max_tok = {"quick": 120, "standard": 256, "extended": 512}.get(mode, config.get("max_tokens", 256))
    cfg = dict(config)
    cfg["max_tokens"] = max_tok

    total_steps = len(models) * (2 if run_cap else 1)
    step = 0
    results = []
    for m in models:
        job.check()
        job.current = m["name"] if isinstance(m, dict) else m
        model_name = m["name"] if isinstance(m, dict) else m
        job.logline(f"benchmarking {model_name}")
        try:
            res = benchmark.run_benchmark(model_name, backend, cfg, profile, base_url, api_key,
                                          trials=trials, do_cold=True, control=job.check)
            bid = db.add_benchmark({
                "run_group": run_group, "model": model_name, "backend": backend,
                "profile": mode, "config_fingerprint": _fp(cfg, profile),
                "metrics": res["metrics"], "telemetry": res["telemetry"],
                "status": res["status"], "error": res["error"],
            })
            res["benchmark_id"] = bid
            results.append(res)
            job.logline(f"  -> {res['metrics'].get('gen_tokens_per_s')} tok/s [{res['status']}]")
        except JobCancelled:
            raise
        except Exception as e:  # noqa: BLE001
            job.logline(f"  !! {model_name} failed: {e} (recovering)")
            results.append({"model": model_name, "status": "error", "error": str(e)})
        step += 1
        job.progress = step / total_steps
        db.update_queue(queue_id, progress=job.progress, current=job.current, log=job.log, status=job.status)

        if run_cap:
            job.check()
            job.current = model_name + " (capabilities)"
            job.logline(f"capability suite {model_name}")
            try:
                cap = capabilities.run_suite(model_name, backend, cfg, profile, base_url, api_key,
                                             benchmark_id=results[-1].get("benchmark_id"))
                results[-1]["capabilities"] = {k: cap[k] for k in
                                               ("objective_pct", "passed", "total_objective")}
            except JobCancelled:
                raise
            except Exception as e:  # noqa: BLE001
                job.logline(f"  !! capabilities failed: {e}")
        step += 1
        job.progress = step / total_steps
        db.update_queue(queue_id, progress=job.progress, current=job.current, log=job.log)

    job.result = {"queue_id": queue_id, "results": results}
    db.update_queue(queue_id, status="completed", progress=1.0, current=None, log=job.log)


def _fp(config: dict, profile: dict) -> str:
    import hashlib
    key = str(sorted(config.items())) + profile.get("fingerprint", "")
    return "fp:" + hashlib.sha1(key.encode()).hexdigest()[:12]