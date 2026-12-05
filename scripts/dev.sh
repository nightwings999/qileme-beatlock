#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -d backend/.venv ]]; then
  python3 -m venv backend/.venv
  backend/.venv/bin/pip install -r backend/requirements.txt
fi

if [[ ! -d frontend/node_modules ]]; then
  (cd frontend && npm install)
fi

cleanup() {
  [[ -n "${BACK_PID:-}" ]] && kill "$BACK_PID" 2>/dev/null || true
  [[ -n "${FRONT_PID:-}" ]] && kill "$FRONT_PID" 2>/dev/null || true
}
trap cleanup EXIT

# Bind 0.0.0.0 so Cursor Cloud port-forward can reach the process.
backend/.venv/bin/uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8765 &
BACK_PID=$!

(cd frontend && npm run dev -- --host 0.0.0.0 --port 4177) &
FRONT_PID=$!

echo "齐了么 UI    → http://127.0.0.1:4177  (Cursor Ports → Open in Browser)"
echo "API+UI(dist) → http://127.0.0.1:8765  (after npm run build; same origin)"
echo "API health   → http://127.0.0.1:8765/api/health"
wait
