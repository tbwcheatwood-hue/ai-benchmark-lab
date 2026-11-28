"""Shared test helpers. Mock data is used ONLY in isolated unit tests and is
never presented as genuine benchmark output."""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def use_temp_db():
    """Point the app at a throwaway SQLite DB for isolated tests."""
    from backend import config
    tmp = tempfile.mkdtemp(prefix="jawbs_test_")
    config.DATA_DIR = __import__("pathlib").Path(tmp)
    config.DB_PATH = config.DATA_DIR / "test.db"
    config.EXPORTS_DIR = config.DATA_DIR / "exports"
    from backend import db
    db.DB_PATH = config.DB_PATH
    db.DATA_DIR = config.DATA_DIR
    # reset thread-local connection
    if hasattr(db._local, "conn"):
        try:
            db._local.conn.close()
        except Exception:
            pass
        del db._local.conn
    db.init_db()
    return tmp


def ollama_available() -> bool:
    import urllib.request
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3).read()
        return True
    except Exception:
        return False


def first_ollama_model() -> str:
    from backend import discovery
    ms = discovery.ollama_installed()
    # pick smallest installed model for speed
    ms.sort(key=lambda m: m.get("size_bytes") or 1e18)
    return ms[0]["name"] if ms else ""


def hf_available() -> bool:
    import urllib.request
    try:
        urllib.request.urlopen("https://huggingface.co/api/models?limit=1", timeout=5).read()
        return True
    except Exception:
        return False