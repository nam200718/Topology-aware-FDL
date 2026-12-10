#!/usr/bin/env bash
# Build the FedHEP v5 Lever Screen Bundle for Google Colab (A100 / L4 / T4).
#   bash scripts/pack_v5_screen_bundle.sh [--with-data]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUT_CODE="fedhep_v5_screen_code_only.tar.gz"
OUT_FULL="fedhep_v5_screen_bundle.tar.gz"
WITH_DATA="${1:-}"

INCLUDE_CODE=(
  src
  scripts
  tests
  requirements.txt
  notebooks/fedhep_v5_screen_colab.ipynb
)

echo "==> Packing FedHEP v5 screen code-only archive..."
tar -czf "$OUT_CODE" --exclude="__pycache__" --exclude="*.pyc" --exclude=".git" "${INCLUDE_CODE[@]}"
echo "Created $OUT_CODE ($(du -h "$OUT_CODE" | cut -f1))"

if [[ "$WITH_DATA" == "--with-data" && -d data/cifar-100-python ]]; then
  echo "==> Packing FedHEP v5 screen full archive with CIFAR-100..."
  tar -czf "$OUT_FULL" --exclude="__pycache__" --exclude="*.pyc" --exclude=".git" "${INCLUDE_CODE[@]}" data/cifar-100-python
  echo "Created $OUT_FULL ($(du -h "$OUT_FULL" | cut -f1))"
fi
