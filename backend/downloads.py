"""Model download operations (real) and deletion.

Downloads are only performed after explicit confirmation (checked in server).
Supports Ollama pulls with live progress and cancellation, and Hugging Face
downloads via the git/HTTP resolve endpoints. Integrity is verified where the
backend provides digests (Ollama).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import db
from .config import DATA_DIR

USER_AGENT = "AI-Benchmark-Lab/1.0"


def run_download(job, did: str, source: str, target: str, body: dict):
    db.update_download(did, status="running")
    try:
        if source == "ollama":
            _ollama_pull(job, did, target, body.get("base_url", "http://localhost:11434"))
        elif source == "huggingface":
            _hf_download(job, did, target, body)
        db.update_download(did, status="completed")
        job.logline(f"download complete: {target}")
    except Exception as e:  # noqa: BLE001
        db.update_download(did, status="failed", error=str(e))
        job.logline(f"download failed: {e}")
        raise


def _ollama_pull(job, did: str, name: str, base_url: str):
    payload = {"model": name, "stream": True}
    req = urllib.request.Request(f"{base_url}/api/pull",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    resp = urllib.request.urlopen(req, timeout=600)
    total = None
    for raw in resp:
        job.check()
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if obj.get("error"):
            raise RuntimeError(obj["error"])
        if obj.get("total"):
            total = obj["total"]
        completed = obj.get("completed") or 0
        if total:
            job.progress = completed / total
            db.update_download(did, received_bytes=completed, total_bytes=total)
        status = obj.get("status")
        if status:
            job.current = status
            job.logline(status)


_SAFE_SEG = re.compile(r"^[A-Za-z0-9._-]+$")


def _safe_component(value: str, label: str) -> str:
    """Validate a single path component (no separators, no traversal)."""
    if not value or not _SAFE_SEG.match(value) or value in (".", ".."):
        raise RuntimeError(f"invalid {label}: {value!r}")
    return value


def _hf_download(job, did: str, target: str, body: dict):
    """Download a single HF file via resolve endpoint with progress."""
    repo = body.get("repo")
    filename = body.get("filename")
    if not repo or not filename:
        raise RuntimeError("repo and filename required for huggingface download")
    # Reject path traversal: repo may contain a single '/' (org/name); filename
    # must be a bare component. Resolve and confirm containment under dest_dir.
    repo_parts = repo.split("/")
    if len(repo_parts) > 2:
        raise RuntimeError("invalid repo: too many path segments")
    for part in repo_parts:
        _safe_component(part, "repo segment")
    _safe_component(filename, "filename")
    if "/" in filename or "\\" in filename or ".." in filename:
        raise RuntimeError("invalid filename: path separators not allowed")
    dest_dir = DATA_DIR / "models" / "__".join(repo_parts)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = (dest_dir / filename).resolve()
    if not str(dest).startswith(str(dest_dir.resolve()) + os.sep):
        raise RuntimeError("resolved destination escapes model storage")
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        total = int(r.headers.get("Content-Length", 0) or 0)
        db.update_download(did, total_bytes=total or None)
        received = 0
        with open(dest, "wb") as f:
            while True:
                job.check()
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                received += len(chunk)
                if total:
                    job.progress = received / total
                db.update_download(did, received_bytes=received)
                job.current = f"{received/1e9:.2f}/{total/1e9:.2f} GB" if total else f"{received/1e9:.2f} GB"
    job.logline(f"saved {dest}")


def delete_model(source: str, name: str, base_url: str = "http://localhost:11434"):
    if source != "ollama":
        return False, "only ollama models can be deleted via API; remove files manually for others"
    try:
        req = urllib.request.Request(f"{base_url}/api/delete",
                                     data=json.dumps({"model": name}).encode(),
                                     headers={"Content-Type": "application/json"}, method="DELETE")
        urllib.request.urlopen(req, timeout=60).read()
        return True, f"deleted {name}"
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.read()[:200]!r}"
    except Exception as e:  # noqa: BLE001
        return False, str(e)