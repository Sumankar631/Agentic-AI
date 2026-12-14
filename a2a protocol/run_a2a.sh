#!/usr/bin/env bash
set -euo pipefail

A2A_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$A2A_DIR/.." && pwd)"
SERVER_SCRIPT="$A2A_DIR/writer_server.py"
CLIENT_SCRIPT="$A2A_DIR/client_agent.py"
STARTUP_TIMEOUT_SECONDS="${STARTUP_TIMEOUT_SECONDS:-60}"

if [[ -n "${PYTHON:-}" ]]; then
    python_cmd="$PYTHON"
elif [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
    python_cmd="$PROJECT_DIR/.venv/bin/python"
elif [[ -x "$PROJECT_DIR/.venv/Scripts/python.exe" ]]; then
    python_cmd="$PROJECT_DIR/.venv/Scripts/python.exe"
elif [[ "$(uname -s)" =~ ^(MINGW|MSYS|CYGWIN) ]] && [[ -x "$PROJECT_DIR/Scripts/python.exe" ]]; then
    python_cmd="$PROJECT_DIR/Scripts/python.exe"
elif command -v python3 >/dev/null 2>&1; then
    python_cmd="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
    python_cmd="$(command -v python)"
else
    echo "Python was not found. Set PYTHON to the desired Python executable." >&2
    exit 1
fi

if ! command -v "$python_cmd" >/dev/null 2>&1 && [[ ! -x "$python_cmd" ]]; then
    echo "Python executable not found: $python_cmd" >&2
    exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required to check whether the A2A server is ready." >&2
    exit 1
fi

server_log="$(mktemp "${TMPDIR:-/tmp}/a2a-writer.XXXXXX")"
server_pid=""

cleanup() {
    local status=$?
    trap - EXIT INT TERM
    if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    rm -f -- "$server_log"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cd "$A2A_DIR"
echo "Starting A2A writer server..."
"$python_cmd" -u "$SERVER_SCRIPT" >"$server_log" 2>&1 &
server_pid=$!

ready=false
start_time=$SECONDS
while (( SECONDS - start_time < STARTUP_TIMEOUT_SECONDS )); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "A2A writer server exited during startup:" >&2
        cat "$server_log" >&2
        exit 1
    fi

    if agent_card="$(curl -fsS --max-time 2 http://127.0.0.1:9999/.well-known/agent-card.json 2>/dev/null)" \
        && printf '%s' "$agent_card" | grep -Eq '"name"[[:space:]]*:[[:space:]]*"Remote Writer Agent"'; then
        ready=true
        break
    fi
    sleep 1
done

if [[ "$ready" != true ]]; then
    echo "A2A writer server was not ready within $STARTUP_TIMEOUT_SECONDS seconds." >&2
    cat "$server_log" >&2
    exit 1
fi

echo "Server is ready; running A2A client..."
"$python_cmd" "$CLIENT_SCRIPT"
