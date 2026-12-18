#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${DIR}/build/nemochonk-hip"
PIDFILE="${DIR}/server.pid"
LOGFILE="${DIR}/server.log"

MODEL_DIR="${MODEL_DIR:-${NEMOCHONK_MODEL_DIR:-./NemoChonk-Nano-95B-A7B-Preview}}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX="${CTX:-131072}"
THREADS="${THREADS:-6}"
API_KEY_FILE="${API_KEY_FILE:-${DIR}/api.key}"

if [[ -f "${PIDFILE}" ]] && kill -0 "$(cat "${PIDFILE}")" 2>/dev/null; then
    echo "nemochonk-hip is already running (PID $(cat "${PIDFILE}")). Run ./stop.sh first." >&2
    exit 1
fi

if pgrep -x llama-server >/dev/null 2>&1; then
    echo "llama-server is currently running. Stop it first (../stop.sh) so VRAM is free." >&2
    exit 1
fi

if [[ ! -d "${MODEL_DIR}" ]]; then
    echo "Model directory not found: ${MODEL_DIR}. Set MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview." >&2
    exit 1
fi

if [[ ! -x "${BIN}" ]]; then
    echo "Binary not found: ${BIN}. Build with: cmake -B build && cmake --build build -j 11" >&2
    exit 1
fi

ARGS=(
    --serve
    --model "${MODEL_DIR}"
    --host "${HOST}"
    --port "${PORT}"
    --ctx "${CTX}"
    --threads "${THREADS}"
)
if [[ -f "${API_KEY_FILE}" ]]; then
    ARGS+=(--api-key-file "${API_KEY_FILE}")
fi
ARGS+=("$@")

echo "Starting nemochonk-hip on http://${HOST}:${PORT} (ctx=${CTX}, threads=${THREADS})..."
echo "Log: ${LOGFILE}"

setsid systemd-run --user --scope -p MemorySwapMax=0 \
    "${BIN}" "${ARGS[@]}" > "${LOGFILE}" 2>&1 < /dev/null &
PID=$!
echo "${PID}" > "${PIDFILE}"

# Wait for /health
for i in $(seq 1 300); do
    if ! kill -0 "${PID}" 2>/dev/null; then
        echo "Server exited prematurely. Check ${LOGFILE}:" >&2
        tail -n 30 "${LOGFILE}" >&2
        rm -f "${PIDFILE}"
        exit 1
    fi
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "nemochonk-hip is ready (PID ${PID})."
        grep -E "Full BIA-TP model loaded|listening on" "${LOGFILE}" || true
        exit 0
    fi
    sleep 1
done

echo "Timed out waiting for /health. Check ${LOGFILE}." >&2
exit 1
