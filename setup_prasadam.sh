#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
VENV_DIR="$BACKEND_DIR/venv"
REQ_FILE="$BACKEND_DIR/requirements.txt"

echo "=================================================="
echo " Prasadam Local Development Setup (Python 3.14)"
echo "=================================================="

if [ ! -f "$REQ_FILE" ]; then
  echo "[ERROR] Missing $REQ_FILE" >&2
  exit 1
fi
if [ ! -f "$FRONTEND_DIR/package.json" ]; then
  echo "[ERROR] Missing $FRONTEND_DIR/package.json" >&2
  exit 1
fi

# Prioritize Apple Silicon Homebrew tools and pyenv shims
export PATH="/opt/homebrew/bin:$HOME/.pyenv/bin:$HOME/.pyenv/shims:$PATH"

# 1. Ensure Python 3.14.10 is installed via pyenv
PYTHON314_BIN=""
if command -v pyenv >/dev/null 2>&1; then
  PYENV_ROOT_DIR="$(pyenv root)"
  TARGET_314="$PYENV_ROOT_DIR/versions/3.14.10"
  if [ ! -x "$TARGET_314/bin/python" ]; then
    echo "[1/5] Installing Python 3.14.10 via pyenv..."
    pyenv install -s 3.14.10
  fi
  if [ -x "$TARGET_314/bin/python" ]; then
    PYTHON314_BIN="$TARGET_314/bin/python"
  fi
elif command -v python3.14 >/dev/null 2>&1; then
  PYTHON314_BIN="$(command -v python3.14)"
fi

if [ -z "$PYTHON314_BIN" ] || [ ! -x "$PYTHON314_BIN" ]; then
  echo "[ERROR] Python 3.14.10 could not be found or installed via pyenv." >&2
  exit 1
fi

echo "[1/5] Using Python interpreter: $PYTHON314_BIN ($("$PYTHON314_BIN" --version))"

# 2. Ensure required native Apple Silicon system packages exist
if command -v brew >/dev/null 2>&1; then
  for pkg in ffmpeg espeak-ng; do
    if ! command -v "$pkg" >/dev/null 2>&1; then
      echo "      Installing missing Homebrew system dependency: $pkg..."
      brew install "$pkg"
    fi
  done
fi

for pkg in ffmpeg espeak-ng; do
  if command -v "$pkg" >/dev/null 2>&1; then
    echo "      $pkg detected: $(command -v "$pkg")"
  else
    echo "[WARN] $pkg not found in PATH."
  fi
done

# 3. Create or validate the sole project virtualenv at backend/venv
if [ -d "$VENV_DIR" ]; then
  if [ ! -x "$VENV_DIR/bin/python" ] || ! "$VENV_DIR/bin/python" -c "import sys; assert sys.version_info[:3] == (3, 14, 10)" >/dev/null 2>&1; then
    echo "[2/5] Existing $VENV_DIR is not Python 3.14.10; replacing cleanly..."
    rm -rf "$VENV_DIR"
  else
    echo "[2/5] Reusing existing Python 3.14.10 virtual environment at $VENV_DIR"
  fi
fi

if [ ! -d "$VENV_DIR" ]; then
  echo "[2/5] Creating virtual environment at $VENV_DIR..."
  "$PYTHON314_BIN" -m venv "$VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"
VENV_PIP="$VENV_DIR/bin/pip"

echo "[3/5] Upgrading pip tooling and installing backend dependencies into $VENV_DIR..."
"$VENV_PY" -m pip install --upgrade pip setuptools wheel
"$VENV_PIP" install -r "$REQ_FILE"

echo "[4/5] Verifying Python 3.14.10 backend imports and api:app..."
"$VENV_PY" -c "
import sys
assert sys.version_info[:2] == (3, 14), f'Expected Python 3.14, got {sys.version}'
import fastapi, uvicorn, pydantic, pytest, pykokoro, torch, soundfile, numpy, google.auth, requests, dotenv, multipart, httpx
print('      Backend imports OK:', sys.version.split()[0], 'at', sys.executable)
"
(
  cd "$BACKEND_DIR"
  "$VENV_PY" -c "import api; assert api.app is not None; print('      api:app import OK')"
)

# 4. Install Node.js LTS via Homebrew if missing or too old for Vite 8 / Vitest 5
NEED_NODE=0
if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  NEED_NODE=1
elif ! node -e "const maj=parseInt(process.versions.node.split('.')[0],10); process.exit(maj>=22?0:1)" >/dev/null 2>&1; then
  NEED_NODE=1
fi

if [ "$NEED_NODE" -eq 1 ]; then
  if command -v brew >/dev/null 2>&1; then
    echo "      Installing latest Node.js LTS via Homebrew..."
    brew install node
  else
    echo "[ERROR] Node.js >=22 LTS and npm are required for the frontend." >&2
    exit 1
  fi
fi

echo "[5/5] Installing frontend dependencies (Node $(node -v), npm $(npm -v))..."
(
  cd "$FRONTEND_DIR"
  if [ -f package-lock.json ] && [ -d node_modules ]; then
    npm ci || npm install
  elif [ -f package-lock.json ]; then
    npm ci
  else
    npm install
  fi
  echo "      Verifying Vite production build..."
  npm run build
)

echo ""
echo "Setup complete!"
echo "Start Prasadam from the project root with:"
echo "  ./start_prasadam.sh"
