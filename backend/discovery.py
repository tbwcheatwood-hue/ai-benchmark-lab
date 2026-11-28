"""Live model discovery from real sources.

Sources:
  * Hugging Face Hub API (models, GGUF repos) -- real metadata.
  * Ollama library + installed models (local API).
  * LM Studio (OpenAI-compatible /v1/models + native management where present).
  * Configurable OpenAI-compatible endpoints.

All metadata is retrieved live and cached in SQLite with a verification
timestamp. Nothing is invented: if a field is unknown it is None.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

from . import db

HF_API = "https://huggingface.co/api"
USER_AGENT = "AI-Benchmark-Lab/1.0 (+local)"


def _http_get(url: str, timeout: float = 15.0, headers: Optional[dict] = None):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return {"_error": f"HTTP {e.code}"}
    except Exception as e:  # noqa: BLE001
        return {"_error": str(e)}


# --------------------------- Hugging Face -------------------------------- #
_PARAM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([bBmM])\b")


def _parse_params(text: str) -> Optional[float]:
    if not text:
        return None
    m = _PARAM_RE.search(text)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    return val if unit == "b" else val / 1000.0


def hf_search(query: str = "", limit: int = 40, filters: Optional[dict] = None) -> list:
    filters = filters or {}
    params = [f"limit={limit}", "full=true", "sort=trendingScore"]
    if query:
        params.append(f"search={urllib.parse.quote(query)}")
    if filters.get("task"):
        params.append(f"filter={urllib.parse.quote(filters['task'])}")
    url = f"{HF_API}/models?" + "&".join(params)
    data = _http_get(url)
    if not isinstance(data, list):
        return []
    out = []
    for m in data:
        tags = m.get("tags", []) or []
        license_ = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
        base = next((t.split(":", 1)[1] for t in tags if t.startswith("base_model:")), None)
        gguf = "gguf" in tags
        out.append({
            "source": "huggingface",
            "name": m.get("id") or m.get("modelId"),
            "repo_id": m.get("id"),
            "task": m.get("pipeline_tag"),
            "library": m.get("library_name"),
            "tags": tags,
            "likes": m.get("likes", 0),
            "downloads": m.get("downloads", 0),
            "trending": m.get("trendingScore", 0),
            "license": license_,
            "base_model": base,
            "is_gguf": gguf,
            "parameter_count_b": _parse_params(m.get("id") or ""),
            "url": f"https://huggingface.co/{m.get('id')}",
            "verified_at": time.time(),
        })
    return out


def hf_model_detail(repo_id: str) -> dict:
    """Fetch real file list + sizes + quantization hints for a repo."""
    data = _http_get(f"{HF_API}/models/{repo_id}?blobs=true")
    if not isinstance(data, dict) or data.get("_error"):
        return {"source": "huggingface", "name": repo_id, "error": data.get("_error", "not found")}
    files = []
    total = 0
    for sib in data.get("siblings", []) or []:
        sz = sib.get("size") or 0
        total += sz
        files.append({"name": sib.get("rfilename"), "size": sz})
    tags = data.get("tags", []) or []
    license_ = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    quants = sorted({q for f in files for q in _quant_from_name(f["name"])})
    return {
        "source": "huggingface",
        "name": repo_id,
        "url": f"https://huggingface.co/{repo_id}",
        "license": license_,
        "parameter_count_b": _parse_params(repo_id),
        "total_size_bytes": total,
        "files": files,
        "quantizations": quants,
        "is_gguf": any(f["name"].lower().endswith(".gguf") for f in files),
        "verified_at": time.time(),
    }


def _quant_from_name(name: str) -> list:
    qs = []
    for q in ("Q2_K", "Q3_K", "Q4_0", "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S",
              "Q6_K", "Q8_0", "F16", "F32", "Q4_K", "IQ4_XS", "Q3_K_M"):
        if q.lower() in name.lower():
            qs.append(q)
    return qs


# ------------------------------ Ollama ----------------------------------- #
def ollama_installed(base_url: str = "http://localhost:11434") -> list:
    data = _http_get(f"{base_url}/api/tags", timeout=6)
    if not isinstance(data, dict) or "models" not in data:
        return []
    out = []
    for m in data["models"]:
        d = m.get("details", {}) or {}
        out.append({
            "source": "ollama",
            "name": m.get("name"),
            "size_bytes": m.get("size"),
            "modified_at": m.get("modified_at"),
            "digest": m.get("digest"),
            "family": d.get("family"),
            "families": d.get("families"),
            "format": d.get("format"),
            "parameter_size": d.get("parameter_size"),
            "quantization": d.get("quantization_level"),
            "parameter_count_b": _parse_params(d.get("parameter_size") or ""),
            "installed": True,
            "url": f"https://ollama.com/library/{m.get('name', '').split(':')[0]}",
            "verified_at": time.time(),
        })
    return out


def ollama_library(query: str = "", limit: int = 30) -> list:
    """The Ollama library page is a Next.js app; use the public registry API."""
    url = "https://ollama.com/api/tags"
    data = _http_get(url, timeout=15)
    if not isinstance(data, dict):
        return []
    models = data.get("models", [])
    q = query.lower()
    if q:
        models = [m for m in models if q in (m.get("name", "").lower())]
    out = []
    for m in models[:limit]:
        name = m.get("name")
        out.append({
            "source": "ollama_library",
            "name": name,
            "description": m.get("description"),
            "parameter_count_b": _parse_params(name),
            "url": f"https://ollama.com/library/{name}",
            "verified_at": time.time(),
        })
    return out


# ----------------------------- LM Studio --------------------------------- #
def lmstudio_models(base_url: str = "http://localhost:1234") -> list:
    data = _http_get(f"{base_url}/v1/models", timeout=5)
    if not isinstance(data, dict) or "data" not in data:
        return []
    out = []
    for m in data["data"]:
        out.append({
            "source": "lmstudio",
            "name": m.get("id"),
            "owned_by": m.get("owned_by"),
            "installed": True,
            "url": None,
            "verified_at": time.time(),
        })
    return out


# ------------------------ OpenAI-compatible ---------------------------- #
def openai_compatible_models(base_url: str, api_key: str = "") -> list:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    data = _http_get(f"{base_url.rstrip('/')}/v1/models", timeout=6, headers=headers)
    if not isinstance(data, dict) or "data" not in data:
        return []
    return [{
        "source": "openai_compatible",
        "name": m.get("id"),
        "base_url": base_url,
        "installed": True,
        "verified_at": time.time(),
    } for m in data["data"]]


# ------------------------------ cache ------------------------------------ #
def discover_all(include_hf: bool = True, hf_query: str = "", include_ollama_lib: bool = False) -> dict:
    """Gather from all reachable sources, cache to DB, return grouped result."""
    result = {"huggingface": [], "ollama": [], "ollama_library": [],
              "lmstudio": [], "openai_compatible": [], "errors": {}}

    if include_hf:
        hf = hf_search(hf_query, limit=40)
        result["huggingface"] = hf
        if hf:
            result["errors"].setdefault("huggingface", None)

    try:
        result["ollama"] = ollama_installed()
    except Exception as e:  # noqa: BLE001
        result["errors"]["ollama"] = str(e)

    if include_ollama_lib:
        result["ollama_library"] = ollama_library(hf_query)

    try:
        result["lmstudio"] = lmstudio_models()
    except Exception as e:  # noqa: BLE001
        result["errors"]["lmstudio"] = str(e)

    from .config import settings
    for ep in settings.get("openai_endpoints", []) or []:
        try:
            got = openai_compatible_models(ep.get("base_url", ""), ep.get("api_key", ""))
            result["openai_compatible"].extend(got)
        except Exception as e:  # noqa: BLE001
            result["errors"][ep.get("name", "endpoint")] = str(e)

    # Cache everything retrieved.
    for group, items in result.items():
        if group == "errors" or not isinstance(items, list):
            continue
        for it in items:
            try:
                db.upsert_catalog(it.get("source", group), it.get("name"), it)
            except Exception:
                pass
    return result


def cached_catalog() -> list:
    return db.get_catalog()