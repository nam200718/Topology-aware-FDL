#!/usr/bin/env bash
# ==============================================================================
# FedHEP "Walk-Up & Go" Unattended Launcher for 4x RTX 5090 Ubuntu Server
#
# Usage at the server:
#   bash scripts/launch_5090_unattended.sh                  # Pre-flight + detached launch
#   bash scripts/launch_5090_unattended.sh --status         # Live progress & heartbeat check
#   bash scripts/launch_5090_unattended.sh --stop           # Graceful stop + pickup archive
#   bash scripts/launch_5090_unattended.sh --retry-failed   # Resume & retry any failed tasks
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Locate Python interpreter (prefer local virtualenv if present)
if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
elif [[ -x "${PROJECT_ROOT}/.venv_linux/bin/python" ]]; then
    PYTHON_BIN="${PROJECT_ROOT}/.venv_linux/bin/python"
else
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi

# Pass-through interactive management flags directly
for arg in "$@"; do
    case "$arg" in
        --status|--stop|--pre-flight)
            exec "${PYTHON_BIN}" scripts/run_5090_parallel_suite.py "$@"
            ;;
    esac
done

echo "========================================================================"
echo "  FedHEP 4x RTX 5090 Walk-Up & Go Launcher"
echo "  Python: ${PYTHON_BIN}"
echo "  Workspace: ${PROJECT_ROOT}"
echo "========================================================================"

# Step 1: Synchronous 60-second Pre-Flight Check while user is at the console
"${PYTHON_BIN}" scripts/run_5090_parallel_suite.py --pre-flight "$@"

# Step 2: Launch detached background orchestrator via nohup
mkdir -p "${PROJECT_ROOT}/outputs/5090_run"
ORCH_LOG="${PROJECT_ROOT}/outputs/5090_run/orchestrator.log"

nohup "${PYTHON_BIN}" scripts/run_5090_parallel_suite.py "$@" > "${ORCH_LOG}" 2>&1 &
ORCH_PID=$!

echo ""
echo "✅ Detached Orchestrator launched in background (PID: ${ORCH_PID})"
echo "   - Master Log       : ${ORCH_LOG}"
echo "   - Check Status     : bash scripts/launch_5090_unattended.sh --status"
echo "   - Graceful Stop    : bash scripts/launch_5090_unattended.sh --stop"
echo "   - Pickup Archive   : ${PROJECT_ROOT}/outputs/results_5090_pickup.tar.gz"
echo ""
echo "You may now safely log out or walk away from the server."
