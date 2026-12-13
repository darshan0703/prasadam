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
    echo "[ERROR] Cannot start $label: existing Prasadam or listener process already occupies port $port." >&2
    lsof -nP -iTCP:"$port" -sTCP:LISTEN >&2 || true
    echo "" >&2
    echo "Existing services must be stopped manually before rerunning ./start_prasadam.sh." >&2
    echo "LM Studio was NOT modified." >&2
    echo "To resolve this conflict:" >&2
    echo "  1. Stop the existing process manually: kill $pids" >&2
    echo "  2. Rerun ./start_prasadam.sh (or use BACKEND_PORT=8003 PORT=5176 ./start_prasadam.sh)" >&2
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

LMS_BIN="${LMS_BIN:-/Users/darshan/.lmstudio/bin/lms}"
eval "$("$VENV_PY" - "$BACKEND_DIR/.env" <<'PY'
import os, shlex, sys
from dotenv import dotenv_values

env_file = sys.argv[1]
vals = dotenv_values(env_file) if os.path.isfile(env_file) else {}
raw_base = (os.environ.get("LM_STUDIO_BASE_URL") or vals.get("LM_STUDIO_BASE_URL") or "http://127.0.0.1:1234/v1").strip().rstrip("/")
api_root = raw_base[:-3].rstrip("/") if raw_base.endswith("/v1") else raw_base
model = (os.environ.get("LM_STUDIO_MODEL") or vals.get("LM_STUDIO_MODEL") or "qwen3.5-4b-mlx").strip()
draft = (os.environ.get("LM_STUDIO_DRAFT_MODEL") or vals.get("LM_STUDIO_DRAFT_MODEL") or "").strip()
ctx = (os.environ.get("LM_STUDIO_CONTEXT_LENGTH") or vals.get("LM_STUDIO_CONTEXT_LENGTH") or "32768").strip()
req_spec = (os.environ.get("LM_STUDIO_REQUIRE_SPECULATIVE") or vals.get("LM_STUDIO_REQUIRE_SPECULATIVE") or "auto").strip().lower()
print(f"LM_STUDIO_URL={shlex.quote(api_root)}")
print(f"LM_STUDIO_MAIN_MODEL={shlex.quote(model)}")
print(f"LM_STUDIO_DRAFT_MODEL={shlex.quote(draft)}")
print(f"LM_STUDIO_CONTEXT_LENGTH={shlex.quote(ctx)}")
print(f"LM_STUDIO_REQUIRE_SPECULATIVE={shlex.quote(req_spec)}")
PY
)"

check_lm_studio_api() {
  "$VENV_PY" - "$LM_STUDIO_URL" <<'PY'
import sys
import urllib.request

base_url = sys.argv[1].rstrip("/")
with urllib.request.urlopen(f"{base_url}/api/v1/models", timeout=2) as resp:
    sys.exit(0 if 200 <= resp.status < 300 else 1)
PY
}

inspect_lm_studio_model() {
  "$VENV_PY" - "$LM_STUDIO_URL" "$LM_STUDIO_MAIN_MODEL" "$LM_STUDIO_CONTEXT_LENGTH" "$LM_STUDIO_DRAFT_MODEL" "$LM_STUDIO_REQUIRE_SPECULATIVE" <<'PY'
import json
import sys
import urllib.request

base_url, target_model, req_ctx_str, req_draft, req_spec_mode = sys.argv[1:6]
req_ctx = int(req_ctx_str)

def norm_base(mid: str) -> str:
    s = (mid or "").strip().lower()
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    if "@" in s:
        s = s.split("@", 1)[0]
    for sfx in ("-mlx-4bit", "-mlx-8bit", "-mlx", "-gguf", ".gguf"):
        if s.endswith(sfx):
            s = s[: -len(sfx)]
            break
    return s

with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/v1/models", timeout=3) as resp:
    payload = json.loads(resp.read().decode("utf-8"))

models = payload.get("models", [])
matched_entries = []
matching_instances = []

for model in models:
    key = str(model.get("key", "")).strip()
    ident = str(model.get("indexedModelIdentifier", "")).strip()
    exact_entry = (key == target_model) or (ident and ident.lower() == target_model.lower())
    entry_hit = exact_entry
    for inst in model.get("loaded_instances", []) or []:
        inst_id = str(inst.get("id", "")).strip()
        if exact_entry or inst_id == target_model or inst_id.startswith(f"{target_model}:"):
            entry_hit = True
            matching_instances.append((model, inst))
    if entry_hit:
        matched_entries.append(model)

if not matched_entries:
    want_base = norm_base(target_model)
    for model in models:
        k = str(model.get("key", "")).strip()
        ident = str(model.get("indexedModelIdentifier", "")).strip()
        if any(cand and norm_base(cand) == want_base for cand in (k, ident)):
            matched_entries.append(model)
            for inst in model.get("loaded_instances", []) or []:
                matching_instances.append((model, inst))

resolved_entry = matched_entries[0] if matched_entries else {}
resolved_key = str(resolved_entry.get("key") or target_model).strip()
resolved_fmt = str(resolved_entry.get("format") or "").strip().lower()

if not matching_instances:
    print(f"NOT_LOADED|||||0||{resolved_key}|{resolved_fmt}|")
    sys.exit(0)

instance_ids = []
for _, inst in matching_instances:
    cid = str(inst.get("id", "")).strip()
    if not cid:
        print(
            f"[ERROR] Found loaded instance for '{resolved_key}' without an instance id.",
            file=sys.stderr,
        )
        sys.exit(1)
    if cid not in instance_ids:
        instance_ids.append(cid)

first_entry, only_inst = matching_instances[0]
inst_id = str(only_inst.get("id", "")).strip()
cfg = only_inst.get("config") or {}
ctx = cfg.get("context_length")
spec_simple = bool(cfg.get("speculative_draft_simple"))
draft_model = str(cfg.get("speculative_draft_model") or "").strip()
inst_fmt = str(first_entry.get("format") or resolved_fmt or "").strip().lower()
inst_engine = str(only_inst.get("engine") or "").strip().lower()

if req_spec_mode in ("1", "true", "yes", "on", "required"):
    need_spec = True
elif req_spec_mode in ("0", "false", "no", "off", "disabled"):
    need_spec = False
elif inst_fmt == "mlx" or inst_engine == "mlx-llm":
    need_spec = False
else:
    need_spec = bool(req_draft and req_draft.lower() not in ("none", "off", "false", "disabled"))

draft_ok = (not need_spec) or (
    spec_simple and (not req_draft or draft_model.lower() == req_draft.lower())
)
valid_ids = {target_model, resolved_key}

if len(matching_instances) == 1 and (inst_id in valid_ids) and ctx == req_ctx and draft_ok:
    print(f"MATCH|{inst_id}|{ctx}|{spec_simple}|{draft_model}|1|{inst_id}|{resolved_key}|{inst_fmt}|{inst_engine}")
    sys.exit(0)

ids_csv = ",".join(instance_ids)
print(
    f"MISMATCH|{inst_id}|{ctx}|{spec_simple}|{draft_model}|{len(matching_instances)}|{ids_csv}|{resolved_key}|{inst_fmt}|{inst_engine}"
)
PY
}

verify_lm_studio_engine_runtime() {
  local rt_model="${1:-$LM_STUDIO_MAIN_MODEL}"
  local rt_fmt="${2:-}"
  local rt_engine="${3:-}"
  "$VENV_PY" - "$LM_STUDIO_URL" "$LM_STUDIO_CONTEXT_LENGTH" "$rt_model" "$rt_fmt" "$rt_engine" "$LM_STUDIO_DRAFT_MODEL" "$LM_STUDIO_REQUIRE_SPECULATIVE" <<'PY'
import glob
import os
import subprocess
import sys
from urllib.parse import urlparse

base_url, req_ctx, rt_model, rt_fmt, rt_engine, req_draft, req_spec_mode = sys.argv[1:8]
host = (urlparse(base_url).hostname or "").lower()
if host not in ("127.0.0.1", "localhost", "::1"):
    sys.exit(0)

is_mlx = (rt_fmt.lower() == "mlx") or (rt_engine.lower() == "mlx-llm") or ("mlx" in rt_model.lower())
ps_out = subprocess.check_output(["ps", "-eo", "command"], text=True)

if is_mlx:
    mlx_workers = [
        line.strip()
        for line in ps_out.splitlines()
        if "llmworker.js" in line or "LM Studio.app" in line
    ]
    if not mlx_workers:
        print(
            "[ERROR] Expected local LM Studio MLX runtime worker process was not found.",
            file=sys.stderr,
        )
        sys.exit(1)
    sys.exit(0)

# GGUF / llama.cpp runtime checks
need_spec = (
    req_spec_mode in ("1", "true", "yes", "on", "required")
    or (req_spec_mode == "auto" and bool(req_draft))
)
llama_cmds = [
    line.strip()
    for line in ps_out.splitlines()
    if "llama-server" in line and "Qwen3.5-4B" in line
]
if not llama_cmds:
    print(
        "[ERROR] Expected local llama-server process for Qwen3.5-4B was not found.",
        file=sys.stderr,
    )
    sys.exit(1)

cmd = llama_cmds[-1]
required_flags = [f"--ctx-size {req_ctx}"]
if need_spec:
    required_flags.extend(["--spec-type draft-simple", "--spec-draft-model"])
missing_flags = [flag for flag in required_flags if flag not in cmd]
if missing_flags:
    print(
        f"[ERROR] llama-server process is missing required runtime flags {missing_flags}: {cmd}",
        file=sys.stderr,
    )
    sys.exit(1)

log_files = sorted(
    glob.glob(os.path.expanduser("~/.lmstudio/server-logs/*/*.log")),
    reverse=True,
)
latest_block = None
for path in log_files[:10]:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        continue
    marker_idx = -1
    for i, line in enumerate(lines):
        if "load_model: loading model" in line and "Qwen3.5-4B" in line:
            marker_idx = i
    if marker_idx != -1:
        latest_block = "".join(lines[marker_idx:marker_idx + 40])
        break

if latest_block is not None and f"n_ctx_slot = {req_ctx}" not in latest_block:
    print(
        f"[ERROR] LM Studio server log does not confirm n_ctx_slot = {req_ctx} for latest Qwen3.5-4B load.",
        file=sys.stderr,
    )
    sys.exit(1)
PY
}

ensure_lm_studio_ready() {
  echo "[LM Studio] Checking CLI and server..."
  if [ ! -x "$LMS_BIN" ]; then
    echo "[ERROR] LM Studio CLI not found or not executable at '$LMS_BIN'." >&2
    exit 1
  fi

  if ! check_lm_studio_api >/dev/null 2>&1; then
    echo "[LM Studio] Server not reachable at $LM_STUDIO_URL; starting with 'lms server start'..."
    "$LMS_BIN" server start

    local server_ready=0
    local i
    for i in $(seq 1 60); do
      if check_lm_studio_api >/dev/null 2>&1; then
        server_ready=1
        break
      fi
      sleep 0.5
    done
    if [ "$server_ready" -ne 1 ]; then
      echo "[ERROR] LM Studio server did not become ready at $LM_STUDIO_URL within 30 seconds." >&2
      exit 1
    fi
  fi

  local model_state status_kind inst_id ctx_val spec_val draft_val inst_count ids_csv resolved_key resolved_fmt resolved_engine
  model_state="$(inspect_lm_studio_model)"
  IFS='|' read -r status_kind inst_id ctx_val spec_val draft_val inst_count ids_csv resolved_key resolved_fmt resolved_engine <<< "$model_state"
  resolved_key="${resolved_key:-$LM_STUDIO_MAIN_MODEL}"

  if [ "$status_kind" = "MATCH" ]; then
    verify_lm_studio_engine_runtime "$resolved_key" "$resolved_fmt" "$resolved_engine"
    echo "[LM Studio] Reusing verified '$inst_id' (engine=${resolved_engine:-unknown}, format=${resolved_fmt:-unknown}, context_length=$ctx_val)."
    return 0
  fi

  if [ "$status_kind" = "MISMATCH" ]; then
    if [ "${inst_count:-0}" -gt 1 ]; then
      echo "[LM Studio] Found $inst_count conflicting '$resolved_key' instances ($ids_csv)."
    else
      echo "[LM Studio] Loaded '$inst_id' does not match required config (context_length=$ctx_val, speculative_draft_simple=$spec_val, draft=${draft_val:-none})."
    fi
    echo "[LM Studio] Unloading conflicting '$resolved_key' instance(s) only (preserving any unrelated models)..."

    local unload_ids unload_id
    IFS=',' read -r -a unload_ids <<< "$ids_csv"
    for unload_id in "${unload_ids[@]}"; do
      if [ -n "$unload_id" ]; then
        echo "[LM Studio] Unloading '$unload_id'..."
        "$LMS_BIN" unload "$unload_id"
      fi
    done

    local unload_state unload_kind unload_id_rem unload_ctx unload_spec unload_draft unload_count unload_rem_csv unload_rkey unload_rfmt unload_reng
    local u
    unload_kind="$status_kind"
    for u in $(seq 1 20); do
      unload_state="$(inspect_lm_studio_model)"
      IFS='|' read -r unload_kind unload_id_rem unload_ctx unload_spec unload_draft unload_count unload_rem_csv unload_rkey unload_rfmt unload_reng <<< "$unload_state"
      if [ "$unload_kind" = "NOT_LOADED" ]; then
        break
      fi
      sleep 0.5
    done
    if [ "$unload_kind" != "NOT_LOADED" ]; then
      echo "[ERROR] Conflicting '$resolved_key' instance(s) remained loaded after unload ($unload_rem_csv)." >&2
      exit 1
    fi
    echo "[LM Studio] Confirmed conflicting '$resolved_key' instance(s) are unloaded."
  fi

  local use_spec=0
  if [ "$LM_STUDIO_REQUIRE_SPECULATIVE" = "true" ] || [ "$LM_STUDIO_REQUIRE_SPECULATIVE" = "1" ]; then
    use_spec=1
  elif [ "$LM_STUDIO_REQUIRE_SPECULATIVE" = "auto" ] && [ "$resolved_fmt" != "mlx" ] && [ -n "$LM_STUDIO_DRAFT_MODEL" ]; then
    use_spec=1
  fi

  if [ "$use_spec" -eq 1 ]; then
    echo "[LM Studio] Loading '$resolved_key' with context=$LM_STUDIO_CONTEXT_LENGTH and speculative draft '$LM_STUDIO_DRAFT_MODEL'..."
    "$LMS_BIN" load "$resolved_key" \
      --context-length "$LM_STUDIO_CONTEXT_LENGTH" \
      --speculative-draft-simple \
      --speculative-draft-model "$LM_STUDIO_DRAFT_MODEL" \
      --identifier "$resolved_key" \
      -y
  else
    echo "[LM Studio] Loading '$resolved_key' (format=${resolved_fmt:-auto}, context=$LM_STUDIO_CONTEXT_LENGTH, no --ttl to avoid 1h auto-unload)..."
    "$LMS_BIN" load "$resolved_key" \
      --context-length "$LM_STUDIO_CONTEXT_LENGTH" \
      --identifier "$resolved_key" \
      -y
  fi

  local verify_state verify_kind verify_id verify_ctx verify_spec verify_draft verify_count verify_ids_csv verify_rkey verify_rfmt verify_reng
  local j
  verify_kind="NOT_LOADED"
  for j in $(seq 1 20); do
    verify_state="$(inspect_lm_studio_model)"
    IFS='|' read -r verify_kind verify_id verify_ctx verify_spec verify_draft verify_count verify_ids_csv verify_rkey verify_rfmt verify_reng <<< "$verify_state"
    if [ "$verify_kind" = "MATCH" ]; then
      break
    fi
    sleep 0.5
  done

  if [ "$verify_kind" != "MATCH" ]; then
    echo "[ERROR] LM Studio model verification failed after load." >&2
    echo "        Expected: count=1 id=$resolved_key context_length=$LM_STUDIO_CONTEXT_LENGTH" >&2
    echo "        Actual  : state=$verify_kind count=${verify_count:-0} ids=${verify_ids_csv:-none} context_length=${verify_ctx:-none} speculative_draft_simple=${verify_spec:-false} draft=${verify_draft:-none}" >&2
    exit 1
  fi

  verify_lm_studio_engine_runtime "${verify_rkey:-$resolved_key}" "$verify_rfmt" "$verify_reng"
  echo "[LM Studio] Verified '$verify_id': engine=${verify_reng:-unknown}, format=${verify_rfmt:-unknown}, count=$verify_count, context_length=$verify_ctx."
}

echo "=================================================="
echo " Starting Prasadam Local Development Stack"
echo "=================================================="
echo "Python   : $ACTIVE_PY ($(python --version 2>&1))"
echo "Node/npm : $(node -v) / npm $(npm -v)"
echo "LM Studio: $LM_STUDIO_URL ($LM_STUDIO_MAIN_MODEL @ ${LM_STUDIO_CONTEXT_LENGTH} ctx)"
echo "Backend  : http://127.0.0.1:$BACKEND_PORT"
echo "Frontend : http://localhost:$FRONTEND_PORT"
echo ""

# 4. Ensure LM Studio server and target model are configured before launching services
ensure_lm_studio_ready

# 5. Launch backend using backend working directory and activated venv
(
  cd "$BACKEND_DIR"
  PRASADAM_LM_STUDIO_PREVERIFIED=1 exec python -m uvicorn api:app --reload --port "$BACKEND_PORT"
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

# 6. Launch frontend dev server on configured port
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
