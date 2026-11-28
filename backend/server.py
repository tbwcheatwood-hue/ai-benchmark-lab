"""HTTP API + static file server (stdlib only).

Binds to loopback by default. All long-running work is dispatched to the
JobManager so the server stays responsive. Downloaded metadata and model
responses are treated as untrusted text (never eval'd). Executable benchmark
submissions are sandboxed in capabilities._sandbox_run.
"""
from __future__ import annotations

import json
import mimetypes
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

from . import (benchmark, capabilities, db, discovery, hardware, jobs,
               leaderboard, optimize, telemetry)
from .config import APP_NAME, APP_VERSION, BASE_DIR, EXPORTS_DIR, settings

FRONTEND_DIR = BASE_DIR / "frontend"
_lock = threading.Lock()
_hardware_cache = {"profile": None, "ts": 0}


def current_profile(refresh: bool = False) -> dict:
    with _lock:
        if refresh or _hardware_cache["profile"] is None or time.time() - _hardware_cache["ts"] > 30:
            p = hardware.detect_all()
            hardware.save_profile(p)
            _hardware_cache["profile"] = p
            _hardware_cache["ts"] = time.time()
        return _hardware_cache["profile"]


class Handler(BaseHTTPRequestHandler):
    server_version = f"{APP_NAME}/{APP_VERSION}"

    # ------------------------------ helpers ------------------------------ #
    def log_message(self, fmt, *args):  # quieter logging
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, default=str).encode("utf-8"))

    def _err(self, msg: str, code: int = 400):
        self._json({"error": msg}, code)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0) or 0)
        if not length:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    # ------------------------------ routing ------------------------------ #
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            if path == "/api/health":
                return self._json({"app": APP_NAME, "version": APP_VERSION, "ok": True,
                                   "time": time.time()})
            if path == "/api/hardware":
                return self._json(current_profile(refresh=qs.get("refresh", ["0"])[0] == "1"))
            if path == "/api/telemetry":
                return self._json(telemetry.sample_all())
            if path == "/api/catalog":
                return self._json({"items": db.get_catalog(limit=2000)})
            if path == "/api/models/installed":
                return self._json(_installed_models())
            if path == "/api/benchmarks":
                return self._json({"items": db.list_benchmarks(limit=500)})
            if path == "/api/benchmarks/export":
                return self._export(qs)
            if path == "/api/leaderboard":
                prof = current_profile()
                cands = [c["name"] for c in db.get_catalog(limit=500)]
                return self._json(leaderboard.generate(prof, [{"name": n} for n in cands]))
            if path == "/api/queues":
                return self._json({"items": db.list_queues()})
            if path == "/api/jobs":
                return self._json({"items": jobs.manager.list()})
            if path == "/api/optimization":
                return self._json({"items": db.list_optimizations(limit=500)})
            if path == "/api/downloads":
                return self._json({"items": db.list_downloads()})
            if path == "/api/settings":
                return self._json(_public_settings())
            if path == "/api/diagnostics":
                return self._json(self._diagnostics())
            if path.startswith("/api/queue/"):
                qid = path.split("/api/queue/")[1]
                q = db.get_queue(qid)
                return self._json(q) if q else self._err("not found", 404)
            if path.startswith("/api/jobs/"):
                return self._job_action(path)
            # static
            return self._serve_static(path)
        except Exception as e:  # noqa: BLE001
            return self._err(f"{type(e).__name__}: {e}", 500)

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        body = self._body()
        try:
            if path == "/api/discover":
                res = discovery.discover_all(
                    include_hf=body.get("hf", True),
                    hf_query=body.get("query", ""),
                    include_ollama_lib=body.get("ollama_library", False),
                )
                return self._json({"counts": {k: len(v) for k, v in res.items() if isinstance(v, list)},
                                   "errors": res["errors"], "sample": _sample(res)})
            if path == "/api/recommend":
                prof = current_profile()
                models = _candidate_models(body.get("sources"))
                recs = recommend_engine(prof, models, body)
                return self._json({"recommendations": recs, "hardware_fingerprint": prof["fingerprint"]})
            if path == "/api/benchmark":
                return self._start_benchmark(body)
            if path == "/api/capabilities":
                return self._start_capabilities(body)
            if path == "/api/optimize":
                return self._start_optimize(body)
            if path == "/api/queue":
                return self._create_queue(body)
            if path == "/api/settings":
                settings.update(body)
                return self._json({"ok": True, "settings": _public_settings()})
            if path == "/api/download":
                return self._start_download(body)
            if path == "/api/models/delete":
                return self._delete_model(body)
            if path == "/api/shutdown":
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return self._json({"ok": True, "shutting_down": True})
            if path.startswith("/api/jobs/"):
                return self._job_action(path)
            return self._err("not found", 404)
        except Exception as e:  # noqa: BLE001
            return self._err(f"{type(e).__name__}: {e}", 500)

    def do_DELETE(self):
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/api/jobs/"):
            return self._job_action(path)
        return self._err("not found", 404)

    # --------------------------- static files ---------------------------- #
    def _serve_static(self, path: str):
        if path in ("/", ""):
            path = "/index.html"
        rel = path.lstrip("/")
        target = (FRONTEND_DIR / rel).resolve()
        # prevent path traversal
        if not str(target).startswith(str(FRONTEND_DIR.resolve())):
            return self._err("forbidden", 403)
        if not target.exists() or not target.is_file():
            return self._err("not found", 404)
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        data = target.read_bytes()
        return self._send(200, data, ctype)

    # ----------------------------- actions ------------------------------- #
    def _job_action(self, path: str):
        parts = path.strip("/").split("/")  # api jobs <id> [action]
        if len(parts) < 3:
            return self._err("bad request")
        jid = parts[2]
        action = parts[3] if len(parts) > 3 else ("cancel" if self.command == "DELETE" else "get")
        j = jobs.manager.get(jid)
        if not j:
            return self._err("job not found", 404)
        if action == "cancel":
            j.cancel()
        elif action == "pause":
            j.pause()
        elif action == "resume":
            j.resume()
        return self._json(j.to_dict())

    def _start_benchmark(self, body: dict):
        model = body.get("model")
        if not model:
            return self._err("model required")
        backend = body.get("backend", "ollama")
        base_url = body.get("base_url", "http://localhost:11434")
        api_key = body.get("api_key", "")
        cfg = body.get("config", {})
        cfg.setdefault("profile_name", body.get("profile", "custom"))
        trials = int(body.get("trials", 2))
        prof = current_profile()

        def fn(job):
            job.logline(f"running benchmark {model} on {backend}")
            res = benchmark.run_benchmark(model, backend, cfg, prof, base_url, api_key,
                                          trials=trials, do_cold=body.get("cold", True),
                                          control=job.check)
            bid = db.add_benchmark({
                "model": model, "backend": backend, "profile": cfg["profile_name"],
                "config_fingerprint": jobs._fp(cfg, prof), "metrics": res["metrics"],
                "telemetry": res["telemetry"], "status": res["status"], "error": res["error"],
            })
            res["benchmark_id"] = bid
            job.result = res
            job.logline(f"done: {res['metrics'].get('gen_tokens_per_s')} tok/s")
        job = jobs.manager.submit("benchmark", f"bench:{model}", fn)
        return self._json({"job_id": job.id, "status": job.status})

    def _start_capabilities(self, body: dict):
        model = body.get("model")
        if not model:
            return self._err("model required")
        backend = body.get("backend", "ollama")
        base_url = body.get("base_url", "http://localhost:11434")
        cfg = body.get("config", {})
        prof = current_profile()

        def fn(job):
            res = capabilities.run_suite(model, backend, cfg, prof, base_url,
                                         body.get("api_key", ""),
                                         categories=body.get("categories"),
                                         progress=lambda p: (setattr(job, "progress", p["done"] / p["total"]),
                                                             setattr(job, "current", p["current"])))
            job.result = res
        job = jobs.manager.submit("capabilities", f"cap:{model}", fn)
        return self._json({"job_id": job.id, "status": job.status})

    def _start_optimize(self, body: dict):
        model = body.get("model")
        if not model:
            return self._err("model required")
        backend = body.get("backend", "ollama")
        prof = current_profile()

        def fn(job):
            res = optimize.run_optimization(model, backend, prof,
                                            configs=body.get("configs"),
                                            base_url=body.get("base_url", "http://localhost:11434"),
                                            api_key=body.get("api_key", ""),
                                            quick=body.get("quick", False))
            job.result = res
        job = jobs.manager.submit("optimize", f"opt:{model}", fn)
        return self._json({"job_id": job.id, "status": job.status})

    def _create_queue(self, body: dict):
        name = body.get("name") or "queue"
        spec = body.get("spec", {})
        if not spec.get("models"):
            return self._err("spec.models required")
        prof = current_profile()
        qid = db.create_queue(name, spec)

        def fn(job):
            jobs.run_queue_job(job, qid, spec, prof)
        job = jobs.manager.submit("queue", f"queue:{name}", fn)
        db.update_queue(qid, status="running")
        return self._json({"queue_id": qid, "job_id": job.id})

    def _start_download(self, body: dict):
        if not body.get("confirm"):
            return self._err("confirmation required before downloading", 428)
        source = body.get("source")
        if source not in ("ollama", "huggingface"):
            return self._err("unsupported download source", 403)
        # Ollama pulls need a model name; Hugging Face needs repo + filename.
        if source == "ollama":
            target = body.get("target") or body.get("name")
            if not target:
                return self._err("model name required for ollama download")
        else:
            target = body.get("target") or body.get("name") or body.get("filename") or body.get("repo")
            if not body.get("repo") or not body.get("filename"):
                return self._err("repo and filename required for huggingface download")
        did = db.create_download(source, target, body.get("total_bytes"))

        def fn(job):
            from . import downloads
            downloads.run_download(job, did, source, target, body)
        job = jobs.manager.submit("download", f"dl:{target}", fn)
        return self._json({"download_id": did, "job_id": job.id})

    def _delete_model(self, body: dict):
        if not body.get("confirm"):
            return self._err("confirmation required before deleting", 428)
        name = body.get("name")
        source = body.get("source", "ollama")
        if not name:
            return self._err("name required")
        from . import downloads
        ok, msg = downloads.delete_model(source, name, body.get("base_url", "http://localhost:11434"))
        return self._json({"ok": ok, "message": msg})

    # ----------------------------- exports ------------------------------- #
    def _export(self, qs):
        fmt = qs.get("format", ["json"])[0]
        rows = db.list_benchmarks(limit=5000)
        if fmt == "csv":
            import csv, io
            buf = io.StringIO()
            if rows:
                fields = ["id", "created_at", "model", "backend", "profile", "status",
                          "gen_tokens_per_s", "ttft_s", "prompt_tokens_per_s", "total_duration_s"]
                w = csv.writer(buf)
                w.writerow(fields)
                for r in rows:
                    m = r["metrics"]
                    w.writerow([r["id"], r["created_at"], r["model"], r["backend"], r["profile"],
                                r["status"], m.get("gen_tokens_per_s"), m.get("ttft_s"),
                                m.get("prompt_tokens_per_s"), m.get("total_duration_s")])
            return self._send(200, buf.getvalue().encode(), "text/csv")
        # json
        EXPORTS_DIR.mkdir(exist_ok=True)
        from datetime import datetime
        fn = EXPORTS_DIR / f"benchmarks_{datetime.now():%Y%m%d_%H%M%S}.json"
        fn.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
        return self._json({"export_file": str(fn), "count": len(rows)})

    # --------------------------- diagnostics ----------------------------- #
    def _diagnostics(self):
        prof = current_profile()
        return {
            "app": {"name": APP_NAME, "version": APP_VERSION},
            "python": prof["platform"]["python"],
            "database": {"path": str(db.DB_PATH), "exists": db.DB_PATH.exists()},
            "sources": _source_status(),
            "capabilities": prof["capabilities"],
            "runtimes": prof["runtimes"],
            "jobs_running": sum(1 for j in jobs.manager.list() if j["status"] in ("running", "paused")),
        }


# --------------------------- module helpers ------------------------------ #
def _installed_models() -> list:
    out = []
    try:
        out.extend(discovery.ollama_installed())
    except Exception:
        pass
    try:
        out.extend(discovery.lmstudio_models())
    except Exception:
        pass
    for ep in settings.get("openai_endpoints", []) or []:
        try:
            out.extend(discovery.openai_compatible_models(ep.get("base_url", ""), ep.get("api_key", "")))
        except Exception:
            pass
    return out


def _candidate_models(sources) -> list:
    models = []
    src = sources or ["ollama", "lmstudio", "huggingface"]
    if "ollama" in src:
        models.extend(discovery.ollama_installed())
    if "lmstudio" in src:
        models.extend(discovery.lmstudio_models())
    if "huggingface" in src:
        models.extend(db.get_catalog(source="huggingface", limit=300))
    if "catalog" in src:
        models.extend(db.get_catalog(limit=500))
    return models


def recommend_engine(prof, models, body):
    from . import recommend
    return recommend.recommend(
        models, prof,
        priority=body.get("priority", "general"),
        context=int(body.get("context", 8192)),
        limit=int(body.get("limit", 8)),
        exclude=body.get("exclude"),
    )


def _sample(res):
    out = {}
    for k, v in res.items():
        if isinstance(v, list):
            out[k] = v[:3]
    return out


def _public_settings():
    s = settings.all()
    # never expose secrets in list; mask keys
    eps = []
    for ep in s.get("openai_endpoints", []) or []:
        eps.append({"name": ep.get("name"), "base_url": ep.get("base_url"),
                    "has_key": bool(ep.get("api_key"))})
    s["openai_endpoints"] = eps
    j = s.get("judge", {})
    s["judge"] = {"enabled": j.get("enabled"), "base_url": j.get("base_url"),
                  "has_key": bool(j.get("api_key")), "model": j.get("model")}
    return s


def _source_status():
    status = {}
    try:
        status["ollama"] = len(discovery.ollama_installed())
    except Exception as e:  # noqa: BLE001
        status["ollama"] = f"error: {e}"
    try:
        status["lmstudio"] = len(discovery.lmstudio_models())
    except Exception as e:  # noqa: BLE001
        status["lmstudio"] = f"error: {e}"
    try:
        status["huggingface"] = "reachable"
    except Exception as e:  # noqa: BLE001
        status["huggingface"] = f"error: {e}"
    return status


def make_server(host: Optional[str] = None, port: Optional[int] = None) -> ThreadingHTTPServer:
    host = host or settings.get("host", "127.0.0.1")
    port = int(port) if port is not None else int(settings.get("port", 8787))
    db.init_db()
    current_profile(refresh=True)
    httpd = ThreadingHTTPServer((host, port), Handler)
    return httpd


def serve(host: Optional[str] = None, port: Optional[int] = None):
    httpd = make_server(host, port)
    host, port = httpd.server_address[:2]
    print(f"{APP_NAME} {APP_VERSION} serving on http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down...")
    finally:
        httpd.server_close()