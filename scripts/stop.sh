#!/usr/bin/env bash
# AI Benchmark Lab — stop script (Linux/macOS)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIDFILE="$DIR/data/server.pid"

if [[ ! -f "$PIDFILE" ]]; then
  echo "No PID file; server not running via start.sh."
  exit 0
fi
PID="$(cat "$PIDFILE")"
if kill -0 "$PID" 2>/dev/null; then
  echo "Stopping server (pid $PID)…"
  kill "$PID" 2>/dev/null || true
  for i in $(seq 1 20); do
    kill -0 "$PID" 2>/dev/null || break
    sleep 0.2
  done
  if kill -0 "$PID" 2>/dev/null; then
    echo "Force killing…"
    kill -9 "$PID" 2>/dev/null || true
  fi
  echo "Stopped."
else
  echo "Process not running (stale PID file)."
fi
rm -f "$PIDFILE"