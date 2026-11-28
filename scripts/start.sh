#!/usr/bin/env bash
# AI Benchmark Lab — start script (Linux/macOS)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8787}"
PIDFILE="$DIR/data/server.pid"

mkdir -p data
if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "Server already running (pid $(cat "$PIDFILE")). Use scripts/stop.sh first."
  exit 0
fi

echo "Starting AI Benchmark Lab on http://$HOST:$PORT"
python3 run.py --host "$HOST" --port "$PORT" &
echo $! > "$PIDFILE"
echo "Started (pid $(cat "$PIDFILE")). Logs: data/server.log"
echo "Open http://$HOST:$PORT in your browser."