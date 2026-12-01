#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
OLLAMA_URL="http://127.0.0.1:11434"
API_URL="http://127.0.0.1:8000"
WEB_URL="http://127.0.0.1:5173"
READY_TIMEOUT_SECONDS="${SOVEREIGN_START_TIMEOUT_SECONDS:-60}"

OLLAMA_PID=""
API_PID=""
WEB_PID=""
API_FILTER_PID=""
OLLAMA_PGID=""
API_PGID=""
WEB_PGID=""
LOG_DIR=""
CLEANING_UP=0

usage() {
    cat <<'EOF'
Usage: ./start_sovereign.sh [--no-browser]

Starts the local Ollama service only if needed, then the SovereignAI API and
workbench. --no-browser is intended for smoke checks; normal startup opens
http://127.0.0.1:5173 automatically.
EOF
}

say() {
    printf '[sovereign] %s\n' "$*"
}

fail() {
    printf '[sovereign] ERROR: %s\n' "$*" >&2
    exit 1
}

NO_BROWSER=0
if [[ $# -gt 1 ]]; then
    usage >&2
    exit 2
fi
if [[ $# -eq 1 ]]; then
    case "$1" in
        --no-browser) NO_BROWSER=1 ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
fi

if ! [[ "$READY_TIMEOUT_SECONDS" =~ ^[0-9]+$ ]] || (( READY_TIMEOUT_SECONDS < 5 || READY_TIMEOUT_SECONDS > 300 )); then
    fail "SOVEREIGN_START_TIMEOUT_SECONDS must be an integer from 5 to 300."
fi

cleanup() {
    local exit_status=$?
    if (( CLEANING_UP )); then
        return
    fi
    CLEANING_UP=1
    trap - EXIT INT TERM

    stop_group() {
        local pgid="$1"
        local pid="$2"
        local label="$3"
        local attempt
        [[ -n "$pgid" ]] || return 0
        if kill -0 -- "-$pgid" 2>/dev/null; then
            say "Stopping $label (started by this script)."
            kill -TERM -- "-$pgid" 2>/dev/null || true
            for ((attempt = 0; attempt < 50; attempt++)); do
                kill -0 -- "-$pgid" 2>/dev/null || break
                sleep 0.1
            done
            if kill -0 -- "-$pgid" 2>/dev/null; then
                kill -KILL -- "-$pgid" 2>/dev/null || true
            fi
        fi
        if [[ -n "$pid" ]]; then
            wait "$pid" 2>/dev/null || true
        fi
    }

    stop_group "$WEB_PGID" "$WEB_PID" "frontend"
    stop_group "$API_PGID" "$API_PID" "backend"
    stop_group "$OLLAMA_PGID" "$OLLAMA_PID" "Ollama"
    if [[ -n "$API_FILTER_PID" ]]; then
        kill "$API_FILTER_PID" 2>/dev/null || true
        wait "$API_FILTER_PID" 2>/dev/null || true
    fi
    if [[ -n "$LOG_DIR" && -d "$LOG_DIR" ]]; then
        rm -rf -- "$LOG_DIR"
    fi
    exit "$exit_status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

required_commands=(curl node npm ollama bwrap prlimit tesseract xdg-open setsid flock pgrep ps awk sed tail tr mkfifo cat)
for command_name in "${required_commands[@]}"; do
    command -v "$command_name" >/dev/null 2>&1 || fail "Required command '$command_name' is missing. Install project prerequisites, then rerun this script."
done

# Use an explicitly configured Python, then an active venv,
# and finally fall back to this project's own .venv.
if [[ -n "${SOVEREIGN_PYTHON:-}" ]]; then
    PYTHON="$SOVEREIGN_PYTHON"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
    PYTHON="$VIRTUAL_ENV/bin/python"
else
    PYTHON="$ROOT_DIR/.venv/bin/python"
fi

[[ -x "$PYTHON" ]] || fail "Python environment is missing or invalid at $PYTHON."
[[ -f "$ROOT_DIR/apps/api/sovereign_api/main.py" ]] || fail "Backend entry point is missing: apps/api/sovereign_api/main.py"
[[ -f "$ROOT_DIR/apps/web/package.json" ]] || fail "Frontend package configuration is missing: apps/web/package.json"
[[ -x "$ROOT_DIR/apps/web/node_modules/.bin/vite" ]] || fail "Frontend dependencies are missing. Run npm ci --prefix apps/web manually; this script does not install packages."

EXPECTED_ORIGIN="http://127.0.0.1:5173"
[[ "${SOVEREIGN_FRONTEND_ORIGIN:-$EXPECTED_ORIGIN}" == "$EXPECTED_ORIGIN" ]] || fail "SOVEREIGN_FRONTEND_ORIGIN must be $EXPECTED_ORIGIN for the configured frontend proxy."
[[ "${SOVEREIGN_OLLAMA_BASE_URL:-$OLLAMA_URL}" == "$OLLAMA_URL" ]] || fail "SOVEREIGN_OLLAMA_BASE_URL must be $OLLAMA_URL for this local startup script."

if [[ ! -e "$ROOT_DIR/.git" || ! -d "$ROOT_DIR/apps/api" || ! -d "$ROOT_DIR/apps/web/src" ]]; then
    fail "Run this script from a complete SovereignAI checkout."
fi
cd -- "$ROOT_DIR"

LOCK_PATH="${TMPDIR:-/tmp}/sovereignai-start-${UID}.lock"
exec 9>"$LOCK_PATH"
flock -n 9 || fail "Another start_sovereign.sh instance is already running."

port_open() {
    local port="$1"
    (exec 3<>"/dev/tcp/127.0.0.1/$port") >/dev/null 2>&1
}

is_sovereign_api() {
    local body="$LOG_DIR/api-health.json"
    curl --noproxy '*' --silent --show-error --fail --max-time 2 \
        "$API_URL/health" -o "$body" 2>/dev/null || return 1
    "$PYTHON" -c \
        'import json,sys; data=json.load(open(sys.argv[1], encoding="utf-8")); sys.exit(0 if data=={"status":"ok","service":"sovereignai-api"} else 1)' \
        "$body" >/dev/null 2>&1
}

is_sovereign_web() {
    local page="$LOG_DIR/frontend-index.html"
    curl --noproxy '*' --silent --show-error --fail --max-time 2 \
        "$WEB_URL/" -o "$page" 2>/dev/null || return 1
    rg -q '<title>SovereignAI — Document Workbench</title>' "$page" \
        && rg -q 'id="root"' "$page"
}

check_application_ports() {
    local port description url
    for port in 8000 5173; do
        if port_open "$port"; then
            if [[ "$port" == 8000 ]]; then
                description="backend API"
                url="$API_URL/health"
            else
                description="frontend"
                url="$WEB_URL/"
            fi
            if [[ "$port" == 8000 ]] && is_sovereign_api; then
                fail "Port $port already serves a $description ($url). To avoid a duplicate, this script will not start another instance or stop the existing one."
            fi
            if [[ "$port" == 5173 ]] && is_sovereign_web; then
                fail "Port $port already serves a $description ($url). To avoid a duplicate, this script will not start another instance or stop the existing one."
            fi
            fail "Port $port is occupied by another process. Inspect it with: ss -ltnp | grep ':$port' ; stop it yourself before starting SovereignAI."
        fi
    done
}

process_group_id() {
    local pid="$1"
    local pgid
    pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]')"
    [[ -n "$pgid" && "$pgid" == "$pid" ]] || return 1
    printf '%s' "$pgid"
}

start_managed() {
    local label="$1"
    local output_target="$2"
    shift 2
    if [[ "$output_target" == "inherit" ]]; then
        setsid -- "$@" &
    else
        setsid -- "$@" > "$output_target" 2>&1 &
    fi
    LAST_PID=$!
    LAST_PGID=""
    if ! LAST_PGID="$(process_group_id "$LAST_PID")"; then
        kill "$LAST_PID" 2>/dev/null || true
        wait "$LAST_PID" 2>/dev/null || true
        fail "Could not isolate the $label process for safe cleanup."
    fi
    say "Started $label (PID $LAST_PID)."
}

wait_for() {
    local label="$1"
    local probe_function="$2"
    local process_pid="$3"
    local seconds
    for ((seconds = 0; seconds < READY_TIMEOUT_SECONDS; seconds++)); do
        if "$probe_function"; then
            say "$label is ready."
            return 0
        fi
        if [[ -n "$process_pid" ]] && ! kill -0 "$process_pid" 2>/dev/null; then
            wait "$process_pid" 2>/dev/null || true
            fail "$label exited before becoming ready. Review the preceding $label output."
        fi
        sleep 1
    done
    fail "$label did not become ready within ${READY_TIMEOUT_SECONDS}s. Review the preceding output."
}

api_ready() {
    curl --noproxy '*' --silent --show-error --fail --max-time 2 \
        "$API_URL/health" >/dev/null 2>&1
}

web_ready() {
    curl --noproxy '*' --silent --show-error --fail --max-time 2 \
        "$WEB_URL/" >/dev/null 2>&1
}

LOG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sovereign-start.XXXXXX")"
chmod 700 "$LOG_DIR"
TAGS_FILE="$LOG_DIR/ollama-tags.json"
API_FIFO="$LOG_DIR/backend-output"
mkfifo -m 600 "$API_FIFO"

ollama_ready() {
    curl --noproxy '*' --silent --show-error --fail --connect-timeout 1 --max-time 3 \
        "$OLLAMA_URL/api/tags" -o "$TAGS_FILE" 2>/dev/null
}

say "Checking required directories, commands, and application ports."
check_application_ports

if ollama_ready; then
    say "Ollama is already responding at $OLLAMA_URL; reusing it."
elif port_open 11434; then
    fail "Port 11434 is occupied, but it is not responding as Ollama. This script will not start or stop another service on that port."
elif pgrep -f '[o]llama serve' >/dev/null 2>&1; then
    say "An Ollama server process already exists; waiting for its API rather than starting a duplicate."
    wait_for "Ollama" ollama_ready ""
else
    say "Ollama is not running; starting the local service."
    start_managed "Ollama" inherit env OLLAMA_HOST=127.0.0.1:11434 ollama serve
    OLLAMA_PID="$LAST_PID"
    OLLAMA_PGID="$LAST_PGID"
    wait_for "Ollama" ollama_ready "$OLLAMA_PID"
fi

say "Ollama runtime is responding. Model defaults are read from private platform settings; startup does not download models."

say "Starting the backend with the verified project entry point."
(
    while IFS= read -r line; do
        printf '[backend] %s\n' "$line"
    done < "$API_FIFO"
) &
API_FILTER_PID=$!
start_managed "backend" "$API_FIFO" "$PYTHON" -c 'from apps.api.sovereign_api.main import run; run()'
API_PID="$LAST_PID"
API_PGID="$LAST_PGID"
wait_for "Backend API" api_ready "$API_PID"
say "Starting the frontend with the configured npm command."
start_managed "frontend" inherit npm --prefix apps/web run dev
WEB_PID="$LAST_PID"
WEB_PGID="$LAST_PGID"
wait_for "Frontend" web_ready "$WEB_PID"

say "SovereignAI is ready at $WEB_URL"
if (( NO_BROWSER )); then
    say "Browser launch skipped (--no-browser)."
else
    if ! xdg-open "$WEB_URL" >/dev/null 2>&1; then
        fail "Could not open the default browser. Open $WEB_URL manually."
    fi
    say "Opened the default browser."
fi
say "Press Ctrl+C to stop only services started by this script."

while :; do
    for service in ollama backend frontend; do
        case "$service" in
            ollama) pid="$OLLAMA_PID"; pgid="$OLLAMA_PGID" ;;
            backend) pid="$API_PID"; pgid="$API_PGID" ;;
            frontend) pid="$WEB_PID"; pgid="$WEB_PGID" ;;
        esac
        if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
            wait "$pid" 2>/dev/null || true
            fail "The $service process exited unexpectedly."
        fi
        if [[ -n "$pgid" ]] && ! kill -0 -- "-$pgid" 2>/dev/null; then
            fail "The $service process group exited unexpectedly."
        fi
    done
    sleep 2
done
