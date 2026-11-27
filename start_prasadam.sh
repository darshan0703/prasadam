#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
VENV_DIR="$BACKEND_DIR/venv"
VENV_PY="$VENV_DIR/bin/python"

BACKEND_PORT="${BACKEND_PORT:-8002}"
FRONTEND_PORT="${PORT:-5175}"

BACKEND_PID=""
FRONTEND_PID=""
CLEANED_UP=0

# Ensure Apple Silicon Homebrew Node LTS, espeak-ng, and ffmpeg resolve first
export PATH="/opt/homebrew/bin:$PATH"
if [ -x "/opt/homebrew/bin/espeak-ng" ] && [ -z "${ESPEAKNG_RUNTIME_EXECUTABLE:-}" ]; then
  export ESPEAKNG_RUNTIME_EXECUTABLE="/opt/homebrew/bin/espeak-ng"
fi

terminate_tree() {
  local root_pid="$1"
  if [ -z "$root_pid" ]; then
    return 0
  fi
  local children=""
  children="$(pgrep -P "$root_pid" 2>/dev/null || true)"
  for child in $children; do
    terminate_tree "$child"
  done
  if kill -0 "$root_pid" 2>/dev/null; then
    kill -TERM "$root_pid" 2>/dev/null || true
  fi
}

force_kill_tree() {
  local root_pid="$1"
  if [ -z "$root_pid" ]; then
    return 0
  fi
  local children=""
  children="$(pgrep -P "$root_pid" 2>/dev/null || true)"
  for child in $children; do
    force_kill_tree "$child"
  done
  if kill -0 "$root_pid" 2>/dev/null; then
    kill -KILL "$root_pid" 2>/dev/null || true
  fi
}

cleanup() {
  local exit_reason="${1:-EXIT}"
  if [ "$CLEANED_UP" -eq 1 ]; then
    return 0
  fi
  CLEANED_UP=1
  set +e
  trap - INT TERM EXIT

  if [ -n "$FRONTEND_PID" ] || [ -n "$BACKEND_PID" ]; then
    echo ""
    echo "Shutting down Prasadam services..."
    terminate_tree "$FRONTEND_PID"
    terminate_tree "$BACKEND_PID"
    sleep 1
    force_kill_tree "$FRONTEND_PID"
    force_kill_tree "$BACKEND_PID"
    wait "$FRONTEND_PID" 2>/dev/null || true
    wait "$BACKEND_PID" 2>/dev/null || true
    echo "Prasadam stopped cleanly."
  fi

  if [ "$exit_reason" = "INT" ] || [ "$exit_reason" = "TERM" ]; then
    exit 0
  fi
}

trap 'cleanup INT' INT
trap 'cleanup TERM' TERM
trap 'cleanup EXIT' EXIT

check_port_free() {
  local port="$1"
  local label="$2"
  local pids=""
  if command -v lsof >/dev/null 2>&1; then
    pids="$(lsof -nP -iTCP:"$port" -sTCP:LISTEN -t 2>/dev/null || true)"
  fi
  if [ -n "$pids" ]; then
    echo "[ERROR] Cannot start $label: port $port is already in use." >&2
    lsof -nP -iTCP:"$port" -sTCP:LISTEN >&2 || true
    echo "" >&2
    echo "To resolve this conflict:" >&2
    echo "  1. Stop the existing process: kill $pids" >&2
    echo "  2. Or launch on alternate ports: BACKEND_PORT=8003 PORT=5176 ./start_prasadam.sh" >&2
    exit 1
  fi
}

# 1. Lightweight environment checks (no installs during startup)
if [ ! -x "$VENV_PY" ]; then
  echo "[ERROR] Backend virtual environment not found at $VENV_DIR." >&2
  echo "Run ./setup_prasadam.sh first to configure Python 3.14.10 and dependencies." >&2
  exit 1
fi

if ! "$VENV_PY" -c "import sys, fastapi, uvicorn, pykokoro, dotenv, multipart; assert sys.version_info[:2] == (3, 14)" >/dev/null 2>&1; then
  echo "[ERROR] Backend environment at $VENV_DIR is missing required Python 3.14 packages." >&2
  echo "Run ./setup_prasadam.sh to repair the environment." >&2
  exit 1
fi

if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "[ERROR] Node.js and npm are required in PATH." >&2
  exit 1
fi

if [ ! -x "$FRONTEND_DIR/node_modules/.bin/vite" ]; then
  echo "[ERROR] Frontend dependencies are missing ($FRONTEND_DIR/node_modules not found)." >&2
  echo "Run ./setup_prasadam.sh first." >&2
  exit 1
fi

if [ ! -f "$BACKEND_DIR/.env" ]; then
  echo "[WARN] $BACKEND_DIR/.env was not found. External LLM/TTS API keys may be unconfigured."
fi

# 2. Check port availability before starting processes
check_port_free "$BACKEND_PORT" "FastAPI backend"
check_port_free "$FRONTEND_PORT" "Vite frontend"

# 3. Strictly activate backend/venv
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"
ACTIVE_PY="$(command -v python)"
if [ "$ACTIVE_PY" != "$VENV_PY" ]; then
  echo "[ERROR] Active python resolved to '$ACTIVE_PY' instead of '$VENV_PY'." >&2
  exit 1
fi

echo "=================================================="
echo " Starting Prasadam Local Development Stack"
echo "=================================================="
echo "Python   : $ACTIVE_PY ($(python --version 2>&1))"
echo "Node/npm : $(node -v) / npm $(npm -v)"
echo "Backend  : http://127.0.0.1:$BACKEND_PORT"
echo "Frontend : http://localhost:$FRONTEND_PORT"
echo ""

# 4. Launch backend using backend working directory and activated venv
(
  cd "$BACKEND_DIR"
  exec python -m uvicorn api:app --reload --port "$BACKEND_PORT"
) &
BACKEND_PID=$!

BACKEND_READY=0
for _ in $(seq 1 30); do
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "[ERROR] FastAPI backend exited unexpectedly during startup." >&2
    wait "$BACKEND_PID" 2>/dev/null || true
    exit 1
  fi
  if "$VENV_PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${BACKEND_PORT}/health', timeout=1)" >/dev/null 2>&1; then
    BACKEND_READY=1
    break
  fi
  sleep 0.5
done

if [ "$BACKEND_READY" -ne 1 ]; then
  echo "[ERROR] FastAPI backend did not respond on http://127.0.0.1:$BACKEND_PORT/health within 15s." >&2
  exit 1
fi

# 5. Launch frontend dev server on configured port
(
  cd "$FRONTEND_DIR"
  BACKEND_PORT="$BACKEND_PORT" PORT="$FRONTEND_PORT" exec npm run dev -- --port "$FRONTEND_PORT" --strictPort
) &
FRONTEND_PID=$!

FRONTEND_READY=0
for _ in $(seq 1 30); do
  if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
    echo "[ERROR] Vite frontend exited unexpectedly during startup." >&2
    wait "$FRONTEND_PID" 2>/dev/null || true
    exit 1
  fi
  if "$VENV_PY" -c "import socket; s=socket.create_connection(('127.0.0.1', ${FRONTEND_PORT}), 1); s.close()" >/dev/null 2>&1 || \
     "$VENV_PY" -c "import socket; s=socket.create_connection(('::1', ${FRONTEND_PORT}), 1); s.close()" >/dev/null 2>&1; then
    FRONTEND_READY=1
    break
  fi
  sleep 0.5
done

if [ "$FRONTEND_READY" -ne 1 ]; then
  echo "[ERROR] Vite frontend did not start listening on port $FRONTEND_PORT within 15s." >&2
  exit 1
fi

echo "--------------------------------------------------"
echo " Prasadam is running!"
echo "  Frontend UI : http://localhost:$FRONTEND_PORT"
echo "  Backend API : http://127.0.0.1:$BACKEND_PORT"
echo "  Health Check: http://127.0.0.1:$BACKEND_PORT/health"
echo " Press Ctrl+C to stop both services cleanly."
echo "--------------------------------------------------"

while kill -0 "$BACKEND_PID" 2>/dev/null && kill -0 "$FRONTEND_PID" 2>/dev/null; do
  sleep 1 || true
done

if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
  echo "[ERROR] FastAPI backend process stopped unexpectedly." >&2
  exit 1
fi
if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
  echo "[ERROR] Vite frontend process stopped unexpectedly." >&2
  exit 1
fi
