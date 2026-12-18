#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDFILE="${DIR}/server.pid"

if [[ ! -f "${PIDFILE}" ]]; then
    echo "No server.pid found."
    exit 0
fi

PID="$(cat "${PIDFILE}")"
if kill -0 "${PID}" 2>/dev/null; then
    echo "Stopping nemochonk-hip (PID ${PID})..."
    kill "${PID}" 2>/dev/null || true
    for _ in $(seq 1 30); do
        if ! kill -0 "${PID}" 2>/dev/null; then
            break
        fi
        sleep 0.5
    done
    if kill -0 "${PID}" 2>/dev/null; then
        kill -9 "${PID}" 2>/dev/null || true
    fi
fi
rm -f "${PIDFILE}"
echo "Stopped."
