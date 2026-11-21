#!/usr/bin/env bash
# ==============================================================================
# Package FedHEP Codebase + Cached Datasets for Transfer to 4x RTX 5090 Server
#
# Creates: ./fedhep_5090_job.tar.gz
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

OUT_ARCHIVE="${PROJECT_ROOT}/fedhep_5090_job.tar.gz"

echo "========================================================================"
echo "  Packing FedHEP Walk-Up Job Bundle for 4x RTX 5090 Server"
echo "========================================================================"

INCLUDE_PATHS=(
    "src"
    "scripts"
    "tests"
    "notebooks"
    "requirements.txt"
    "setup_env.sh"
    "SERVER_ADMIN_JOB_SPEC.md"
)

if [[ -d "${PROJECT_ROOT}/data" ]]; then
    echo "  [+] Including local './data' directory for offline/air-gapped execution"
    INCLUDE_PATHS+=("data")
else
    echo "  [!] './data' directory not found locally; server will download datasets on pre-flight"
fi

tar -czf "${OUT_ARCHIVE}" \
    --exclude="__pycache__" \
    --exclude="*.pyc" \
    --exclude=".git" \
    --exclude="data/*.tar.gz" \
    --exclude="data/*.tgz" \
    --exclude="data/*.zip" \
    --exclude="data/MNIST/raw/*.gz" \
    "${INCLUDE_PATHS[@]}"

# Also create a lightweight code-only bundle (<200 KB) for instant Kaggle upload
CODE_ONLY_ARCHIVE="${PROJECT_ROOT}/fedhep_kaggle_code_only.tar.gz"
tar -czf "${CODE_ONLY_ARCHIVE}" \
    --exclude="__pycache__" \
    --exclude="*.pyc" \
    --exclude=".git" \
    "src" "scripts" "tests" "notebooks" "requirements.txt" "setup_env.sh" "SERVER_ADMIN_JOB_SPEC.md"

SIZE_H="$(du -h "${OUT_ARCHIVE}" | cut -f1)"
SIZE_CODE_H="$(du -h "${CODE_ONLY_ARCHIVE}" | cut -f1)"
echo "========================================================================"
echo "✅ Created full job archive (with extracted data, Kaggle-safe): ${OUT_ARCHIVE} (${SIZE_H})"
echo "✅ Created lightweight code-only archive (instant Kaggle upload): ${CODE_ONLY_ARCHIVE} (${SIZE_CODE_H})"
echo ""
echo "On the 4x RTX 5090 Ubuntu server (or Kaggle):"
echo "  1. Upload either archive to Kaggle Datasets (no nested .tar.gz conflict!)"
echo "  2. Or on the 5090 server: tar -xzf fedhep_5090_job.tar.gz && bash scripts/launch_5090_unattended.sh"
echo "========================================================================"
