"""SQLite persistence layer.

Stores benchmark results, hardware profiles, model catalogs, capability test
results, optimization runs, queues and settings. Uses only the stdlib sqlite3
module with WAL mode for concurrent reads during long benchmark runs.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from .config import DB_PATH, DATA_DIR

_local = threading.local()
_write_lock = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS hardware_profiles (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    fingerprint TEXT NOT NULL,
    data TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_catalog (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    name TEXT NOT NULL,
    metadata TEXT NOT NULL,
    verified_at REAL NOT NULL,
    UNIQUE(source, name)
);

CREATE TABLE IF NOT EXISTS benchmarks (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    run_group TEXT,
    model TEXT NOT NULL,
    backend TEXT NOT NULL,
    profile TEXT NOT NULL,
    config_fingerprint TEXT NOT NULL,
    metrics TEXT NOT NULL,
    telemetry TEXT,
    status TEXT NOT NULL,
    error TEXT,
    duration_s REAL
);

CREATE TABLE IF NOT EXISTS capability_results (
    id TEXT PRIMARY KEY,
    benchmark_id TEXT,
    created_at REAL NOT NULL,
    model TEXT NOT NULL,
    suite TEXT NOT NULL,
    category TEXT NOT NULL,
    prompt TEXT NOT NULL,
    response TEXT NOT NULL,
    score REAL NOT NULL,
    max_score REAL NOT NULL,
    passed INTEGER NOT NULL,
    scoring TEXT NOT NULL,
    subjective INTEGER NOT NULL,
    meta TEXT
);

CREATE TABLE IF NOT EXISTS optimization_runs (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    model TEXT NOT NULL,
    hardware_fingerprint TEXT NOT NULL,
    config TEXT NOT NULL,
    metrics TEXT NOT NULL,
    score REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS queues (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    name TEXT NOT NULL,
    spec TEXT NOT NULL,
    status TEXT NOT NULL,
    progress REAL DEFAULT 0,
    current TEXT,
    log TEXT
);

CREATE TABLE IF NOT EXISTS downloads (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    total_bytes INTEGER,
    received_bytes INTEGER DEFAULT 0,
    status TEXT NOT NULL,
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_bench_model ON benchmarks(model);
CREATE INDEX IF NOT EXISTS idx_bench_group ON benchmarks(run_group);
CREATE INDEX IF NOT EXISTS idx_cap_bench ON capability_results(benchmark_id);
CREATE INDEX IF NOT EXISTS idx_cat_source ON model_catalog(source);
"""


def _conn() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    if conn is None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(DB_PATH), timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA synchronous=NORMAL")
        _local.conn = conn
    return conn


def init_db() -> None:
    with _write_lock:
        conn = _conn()
        conn.executescript(SCHEMA)
        conn.commit()


def _now() -> float:
    return time.time()


def _uid() -> str:
    return uuid.uuid4().hex


def _json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


# ----------------------------- settings ---------------------------------- #
def set_setting(key: str, value: Any) -> None:
    with _write_lock:
        _conn().execute(
            "INSERT INTO settings(key,value,updated_at) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (key, _json(value), _now()),
        )
        _conn().commit()


def get_setting(key: str, default: Any = None) -> Any:
    row = _conn().execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    if not row:
        return default
    try:
        return json.loads(row["value"])
    except Exception:
        return default


# -------------------------- hardware profiles ---------------------------- #
def save_hardware_profile(fingerprint: str, data: dict) -> str:
    pid = _uid()
    with _write_lock:
        _conn().execute(
            "INSERT INTO hardware_profiles(id,created_at,fingerprint,data) VALUES(?,?,?,?)",
            (pid, _now(), fingerprint, _json(data)),
        )
        _conn().commit()
    return pid


def list_hardware_profiles(limit: int = 50):
    rows = _conn().execute(
        "SELECT * FROM hardware_profiles ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    return [_row_to_dict(r, "data") for r in rows]


# --------------------------- model catalog ------------------------------- #
def upsert_catalog(source: str, name: str, metadata: dict) -> None:
    with _write_lock:
        _conn().execute(
            "INSERT INTO model_catalog(id,source,name,metadata,verified_at) VALUES(?,?,?,?,?) "
            "ON CONFLICT(source,name) DO UPDATE SET metadata=excluded.metadata, verified_at=excluded.verified_at",
            (_uid(), source, name, _json(metadata), _now()),
        )
        _conn().commit()


def get_catalog(source: Optional[str] = None, limit: int = 500):
    if source:
        rows = _conn().execute(
            "SELECT * FROM model_catalog WHERE source=? ORDER BY verified_at DESC LIMIT ?",
            (source, limit),
        ).fetchall()
    else:
        rows = _conn().execute(
            "SELECT * FROM model_catalog ORDER BY verified_at DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        meta = {}
        try:
            meta = json.loads(d.pop("metadata") or "{}")
        except Exception:
            pass
        merged = {**meta, "id": d.get("id"), "source": d.get("source"),
                  "name": d.get("name"), "verified_at": d.get("verified_at")}
        out.append(merged)
    return out


def catalog_verified_at(source: str, name: str) -> Optional[float]:
    row = _conn().execute(
        "SELECT verified_at FROM model_catalog WHERE source=? AND name=?", (source, name)
    ).fetchone()
    return row["verified_at"] if row else None


# ----------------------------- benchmarks -------------------------------- #
def add_benchmark(rec: dict) -> str:
    bid = rec.get("id") or _uid()
    with _write_lock:
        _conn().execute(
            "INSERT INTO benchmarks(id,created_at,run_group,model,backend,profile,"
            "config_fingerprint,metrics,telemetry,status,error,duration_s) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                bid,
                rec.get("created_at", _now()),
                rec.get("run_group"),
                rec["model"],
                rec["backend"],
                rec["profile"],
                rec["config_fingerprint"],
                _json(rec.get("metrics", {})),
                _json(rec.get("telemetry")),
                rec.get("status", "complete"),
                rec.get("error"),
                rec.get("duration_s"),
            ),
        )
        _conn().commit()
    return bid


def list_benchmarks(limit: int = 200, run_group: Optional[str] = None):
    if run_group:
        rows = _conn().execute(
            "SELECT * FROM benchmarks WHERE run_group=? ORDER BY created_at DESC LIMIT ?",
            (run_group, limit),
        ).fetchall()
    else:
        rows = _conn().execute(
            "SELECT * FROM benchmarks ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["metrics"] = json.loads(d["metrics"]) if d["metrics"] else {}
        d["telemetry"] = json.loads(d["telemetry"]) if d["telemetry"] else None
        out.append(d)
    return out


def get_benchmark(bid: str):
    row = _conn().execute("SELECT * FROM benchmarks WHERE id=?", (bid,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["metrics"] = json.loads(d["metrics"]) if d["metrics"] else {}
    d["telemetry"] = json.loads(d["telemetry"]) if d["telemetry"] else None
    return d


# ------------------------- capability results ---------------------------- #
def add_capability_result(rec: dict) -> str:
    cid = rec.get("id") or _uid()
    with _write_lock:
        _conn().execute(
            "INSERT INTO capability_results(id,benchmark_id,created_at,model,suite,category,"
            "prompt,response,score,max_score,passed,scoring,subjective,meta) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                cid,
                rec.get("benchmark_id"),
                rec.get("created_at", _now()),
                rec["model"],
                rec["suite"],
                rec["category"],
                rec["prompt"],
                rec["response"],
                float(rec["score"]),
                float(rec["max_score"]),
                1 if rec["passed"] else 0,
                _json(rec.get("scoring", {})),
                1 if rec.get("subjective") else 0,
                _json(rec.get("meta")),
            ),
        )
        _conn().commit()
    return cid


def list_capability_results(benchmark_id: Optional[str] = None, model: Optional[str] = None, limit: int = 1000):
    q = "SELECT * FROM capability_results"
    clauses, params = [], []
    if benchmark_id:
        clauses.append("benchmark_id=?")
        params.append(benchmark_id)
    if model:
        clauses.append("model=?")
        params.append(model)
    if clauses:
        q += " WHERE " + " AND ".join(clauses)
    q += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    rows = _conn().execute(q, params).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["passed"] = bool(d["passed"])
        d["subjective"] = bool(d["subjective"])
        d["scoring"] = json.loads(d["scoring"]) if d["scoring"] else {}
        d["meta"] = json.loads(d["meta"]) if d["meta"] else None
        out.append(d)
    return out


# ------------------------- optimization runs ----------------------------- #
def add_optimization(rec: dict) -> str:
    oid = _uid()
    with _write_lock:
        _conn().execute(
            "INSERT INTO optimization_runs(id,created_at,model,hardware_fingerprint,config,metrics,score) "
            "VALUES(?,?,?,?,?,?,?)",
            (
                oid,
                _now(),
                rec["model"],
                rec["hardware_fingerprint"],
                _json(rec["config"]),
                _json(rec["metrics"]),
                float(rec["score"]),
            ),
        )
        _conn().commit()
    return oid


def list_optimizations(model: Optional[str] = None, limit: int = 500):
    if model:
        rows = _conn().execute(
            "SELECT * FROM optimization_runs WHERE model=? ORDER BY score DESC LIMIT ?", (model, limit)
        ).fetchall()
    else:
        rows = _conn().execute(
            "SELECT * FROM optimization_runs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["config"] = json.loads(d["config"]) if d["config"] else {}
        d["metrics"] = json.loads(d["metrics"]) if d["metrics"] else {}
        out.append(d)
    return out


# ------------------------------- queues ---------------------------------- #
def create_queue(name: str, spec: dict) -> str:
    qid = _uid()
    with _write_lock:
        _conn().execute(
            "INSERT INTO queues(id,created_at,name,spec,status,progress,current,log) VALUES(?,?,?,?,?,?,?,?)",
            (qid, _now(), name, _json(spec), "pending", 0.0, None, _json([])),
        )
        _conn().commit()
    return qid


def update_queue(qid: str, **fields) -> None:
    allowed = {"status", "progress", "current", "log", "spec", "name"}
    sets, params = [], []
    for k, v in fields.items():
        if k in allowed:
            sets.append(f"{k}=?")
            params.append(_json(v) if k in ("log", "spec") else v)
    if not sets:
        return
    params.append(qid)
    with _write_lock:
        _conn().execute(f"UPDATE queues SET {','.join(sets)} WHERE id=?", params)
        _conn().commit()


def get_queue(qid: str):
    row = _conn().execute("SELECT * FROM queues WHERE id=?", (qid,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["spec"] = json.loads(d["spec"]) if d["spec"] else {}
    d["log"] = json.loads(d["log"]) if d["log"] else []
    return d


def list_queues(limit: int = 50):
    rows = _conn().execute("SELECT * FROM queues ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["spec"] = json.loads(d["spec"]) if d["spec"] else {}
        d["log"] = json.loads(d["log"]) if d["log"] else []
        out.append(d)
    return out


# ----------------------------- downloads --------------------------------- #
def create_download(source: str, target: str, total_bytes: Optional[int]) -> str:
    did = _uid()
    with _write_lock:
        _conn().execute(
            "INSERT INTO downloads(id,created_at,source,target,total_bytes,received_bytes,status) "
            "VALUES(?,?,?,?,?,?,?)",
            (did, _now(), source, target, total_bytes, 0, "pending"),
        )
        _conn().commit()
    return did


def update_download(did: str, **fields) -> None:
    allowed = {"status", "received_bytes", "total_bytes", "error"}
    sets, params = [], []
    for k, v in fields.items():
        if k in allowed:
            sets.append(f"{k}=?")
            params.append(v)
    if not sets:
        return
    params.append(did)
    with _write_lock:
        _conn().execute(f"UPDATE downloads SET {','.join(sets)} WHERE id=?", params)
        _conn().commit()


def list_downloads(limit: int = 50):
    rows = _conn().execute("SELECT * FROM downloads ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


# ------------------------------ helpers ---------------------------------- #
def _row_to_dict(row: sqlite3.Row, json_field: str) -> dict:
    d = dict(row)
    if json_field in d and isinstance(d[json_field], str):
        try:
            d[json_field] = json.loads(d[json_field])
        except Exception:
            pass
    return d


def reset_all() -> None:
    """Clear all benchmark data (used by tests). Does not touch config file."""
    with _write_lock:
        c = _conn()
        for t in ("benchmarks", "capability_results", "optimization_runs", "queues",
                  "downloads", "model_catalog", "hardware_profiles", "settings"):
            c.execute(f"DELETE FROM {t}")
        c.commit()