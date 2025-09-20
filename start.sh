#!/usr/bin/env bash

set -euo pipefail

# Simple one-shot launcher for the RAG pipeline + Gradio
# - Starts/creates Qdrant container
# - Activates conda env 'dotsocr'
# - Starts FastAPI (uvicorn) in background
# - Starts Gradio UI in background
# - Prints URLs and quick status
#
# Usage:
#   bash start.sh              # start everything
#   bash start.sh stop         # stop API + Gradio (keeps Qdrant up)
#   bash start.sh status       # show status
#   MODEL=<ollama_model> bash start.sh   # override model (env)

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

API_LOG="${PROJECT_DIR}/api.out"
GRADIO_LOG="${PROJECT_DIR}/gradio.out"
API_PID_FILE="${PROJECT_DIR}/.api.pid"
GRADIO_PID_FILE="${PROJECT_DIR}/.gradio.pid"

CONDA_ENV="dotsocr"
DEFAULT_MODEL="custom-qwen3_30b_a3b_Q3_K_S:latest"
FALLBACK_MODEL="qwen2.5:3b-instruct-fp16"

info() { echo -e "\033[0;32m$*\033[0m"; }
warn() { echo -e "\033[1;33m$*\033[0m" 1>&2; }
err()  { echo -e "\033[0;31m$*\033[0m" 1>&2; }

# Ensure local HF caches to avoid filling default disk and disable xet backend
export HF_HOME="${PROJECT_DIR}/data/hf_home"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export HF_HUB_DISABLE_XET=1
mkdir -p "$TRANSFORMERS_CACHE" "$HUGGINGFACE_HUB_CACHE" >/dev/null 2>&1 || true

mem_available_gib() {
  awk '/MemAvailable/ { printf "%.1f\n", $2/1024/1024 }' /proc/meminfo 2>/dev/null || echo "0"
}

need_cmd() { command -v "$1" >/dev/null 2>&1 || { err "Missing command: $1"; exit 1; }; }

activate_conda() {
  if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV" || { err "Failed to activate conda env '$CONDA_ENV'"; exit 1; }
  else
    err "Conda not found. Please install/activate it and ensure env '$CONDA_ENV' exists."
    exit 1
  fi
}

start_qdrant() {
  if docker ps -a --format '{{.Names}}' | grep -qx 'qdrant'; then
    docker start qdrant >/dev/null
  else
    info "Creating Qdrant container..."
    docker run -d --restart unless-stopped --name qdrant \
      -p 6333:6333 -p 6334:6334 \
      -v "${PROJECT_DIR}/data/qdrant:/qdrant/storage" \
      qdrant/qdrant:latest >/dev/null
  fi
  # Wait until Qdrant responds
  for i in {1..20}; do
    if curl -sf http://localhost:6333/collections >/dev/null; then
      info "Qdrant is up"
      return 0
    fi
    sleep 1
  done
  err "Qdrant did not become ready on :6333"
  exit 1
}

pick_model() {
  local desired="${MODEL:-$DEFAULT_MODEL}"
  local avail
  avail="$(mem_available_gib)" || avail="0"
  # Heuristic: require >= 12 GiB for the 30B Q3 model
  if [[ "$desired" == "$DEFAULT_MODEL" ]]; then
    if awk "BEGIN {exit !($avail < 12.0)}"; then
      warn "Available RAM ${avail} GiB is low for ${DEFAULT_MODEL}. Using fallback model: ${FALLBACK_MODEL}"
      echo "$FALLBACK_MODEL"
      return 0
    fi
  fi
  # Trim ANSI and whitespace just in case
  echo "$desired" | sed -E 's/\x1B\[[0-9;]*[A-Za-z]//g' | tr -d '\r' | sed 's/^ *//;s/ *$//'
}

start_api() {
  # Kill any previous instance
  if [[ -f "$API_PID_FILE" ]] && ps -p "$(cat "$API_PID_FILE" 2>/dev/null)" >/dev/null 2>&1; then
    kill "$(cat "$API_PID_FILE")" 2>/dev/null || true
    sleep 1
  fi

  local model
  model="$(pick_model)"

  info "Starting API (model=${model})..."
  # Ensure model exists locally (best-effort pull)
  { command -v ollama >/dev/null 2>&1 && ollama list | grep -q "^${model}[[:space:]]" || ollama pull "$model"; } >/dev/null 2>&1 || true
  OLLAMA_MODEL="$model" nohup uvicorn main:app --host 0.0.0.0 --port 8000 >"$API_LOG" 2>&1 &
  echo $! > "$API_PID_FILE"

  # Wait until health responds
  for i in {1..30}; do
    if curl -sf http://localhost:8000/api/v1/health/ >/dev/null; then
      info "API is up on http://localhost:8000"
      return 0
    fi
    sleep 1
  done
  warn "API health did not respond yet; check logs: $API_LOG"
}

start_gradio() {
  # Kill any previous instance
  if [[ -f "$GRADIO_PID_FILE" ]] && ps -p "$(cat "$GRADIO_PID_FILE" 2>/dev/null)" >/dev/null 2>&1; then
    kill "$(cat "$GRADIO_PID_FILE")" 2>/dev/null || true
    sleep 1
  fi

  info "Starting Gradio UI..."
  nohup python gradio_demo.py >"$GRADIO_LOG" 2>&1 &
  echo $! > "$GRADIO_PID_FILE"

  # Wait for UI
  for i in {1..30}; do
    if curl -sf http://127.0.0.1:7860 >/dev/null; then
      info "Gradio UI is up on http://127.0.0.1:7860"
      return 0
    fi
    sleep 1
  done
  warn "Gradio UI not reachable yet; check logs: $GRADIO_LOG"
}

stop_services() {
  info "Stopping API + Gradio..."
  if [[ -f "$API_PID_FILE" ]]; then
    kill "$(cat "$API_PID_FILE" 2>/dev/null)" 2>/dev/null || true
    rm -f "$API_PID_FILE"
  fi
  if pgrep -f "uvicorn main:app" >/dev/null 2>&1; then
    pkill -f "uvicorn main:app" || true
  fi
  if [[ -f "$GRADIO_PID_FILE" ]]; then
    kill "$(cat "$GRADIO_PID_FILE" 2>/dev/null)" 2>/dev/null || true
    rm -f "$GRADIO_PID_FILE"
  fi
  if pgrep -f "gradio_demo.py" >/dev/null 2>&1; then
    pkill -f "gradio_demo.py" || true
  fi
  info "Done. Qdrant left running. To stop Qdrant: docker stop qdrant"
}

status() {
  echo "== Status =="
  echo "Qdrant: $(docker ps --format '{{.Names}}\t{{.Status}}' | awk '$1=="qdrant"{print $2,$3,$4; found=1} END{if(!found) print "not running"}')"
  echo -n "API:    "; curl -sf http://localhost:8000/api/v1/health/ || echo "down"; echo
  echo -n "Gradio: "; if curl -sf http://127.0.0.1:7860 >/dev/null; then echo "up"; else echo "down"; fi
  echo "Logs:   $API_LOG, $GRADIO_LOG"
}

cmd="${1:-start}"

case "$cmd" in
  start)
    need_cmd docker
    need_cmd curl
    activate_conda
    start_qdrant
    start_api
    start_gradio
    echo
    echo "Open UI: http://127.0.0.1:7860"
    echo "API docs: http://localhost:8000/docs"
    ;;
  stop)
    activate_conda || true
    stop_services
    ;;
  status)
    status
    ;;
  *)
    echo "Usage: bash start.sh [start|stop|status]" >&2
    exit 1
    ;;
esac






