#!/usr/bin/env bash
# AI Benchmark Lab — install / setup script (Linux/macOS)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

echo "== AI Benchmark Lab installer =="
echo "Project: $DIR"

# Python check
if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: python3 (>=3.10) is required." >&2
  exit 1
fi
PYVER=$(python3 -c 'import sys;print("%d.%d"%sys.version_info[:2])')
echo "Found Python $PYVER"

# No third-party deps, but verify stdlib sqlite3 + venv availability.
python3 - <<'PY'
import sqlite3, sys
print("sqlite3 module OK", sqlite3.sqlite_version)
PY

mkdir -p data exports

# Initialize DB schema
python3 -c "from backend import db; db.init_db(); print('database initialized')"

echo
echo "Installation complete. Start the app with:"
echo "  ./scripts/start.sh"
echo "or:  python3 run.py"