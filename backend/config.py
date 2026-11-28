"""Application configuration and settings persistence.

Zero third-party dependencies. Settings are stored in SQLite (see db.py) and
mirrored to a JSON file for easy inspection. Secrets (API keys for optional
OpenAI-compatible endpoints) are stored locally only and never required for
core functionality.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

APP_NAME = "AI Benchmark Lab"
APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
EXPORTS_DIR = BASE_DIR / "exports"
DB_PATH = DATA_DIR / "jawbs.db"
CONFIG_PATH = DATA_DIR / "config.json"

# Default bind is loopback only (security requirement).
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787

DEFAULT_SETTINGS = {
    "host": DEFAULT_HOST,
    "port": DEFAULT_PORT,
    # Optional OpenAI-compatible endpoints the user adds. Each entry:
    # {"name": str, "base_url": str, "api_key": str, "models": [..]}
    "openai_endpoints": [],
    # Telemetry polling interval (ms) for live monitoring.
    "telemetry_interval_ms": 1000,
    # Default benchmark profile.
    "default_profile": "standard",
    # Maximum concurrent benchmark workers (kept low to avoid resource abuse).
    "max_workers": 1,
    # Whether to allow downloading models (requires explicit per-action confirm).
    "allow_downloads": True,
    # Subjective AI judge endpoint (optional). Never replaces objective metrics.
    "judge": {"enabled": False, "base_url": "", "api_key": "", "model": ""},
}


def _load_file() -> dict:
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_file(data: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


class Settings:
    """In-memory settings with JSON persistence and DB override support."""

    def __init__(self) -> None:
        self._data = dict(DEFAULT_SETTINGS)
        self._data.update(_load_file())

    def get(self, key, default=None):
        return self._data.get(key, default)

    def set(self, key, value) -> None:
        self._data[key] = value
        _save_file(self._data)

    def update(self, values: dict) -> None:
        for k, v in values.items():
            self._data[k] = v
        _save_file(self._data)

    def all(self) -> dict:
        return dict(self._data)

    def reload(self) -> None:
        self._data = dict(DEFAULT_SETTINGS)
        self._data.update(_load_file())


settings = Settings()