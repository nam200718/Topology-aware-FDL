#!/usr/bin/env bash
# Build the Paper-Matched FedHEP v4 Experiment Bundle for Google Colab A100.
#   bash scripts/pack_v4_paper_bundle.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUT="fedhep_v4_paper_bundle.tar.gz"
OUT_CODE="fedhep_v4_paper_code_only.tar.gz"

INCLUDE_CODE=(
  src
  scripts
  tests
  outputs/master_experimental_data.json
  requirements.txt
  notebooks/fedhep_v4_paper_a100_colab.ipynb
)

echo "==> Packing paper-v4 code-only archive..."
tar -czf "$OUT_CODE" --exclude="__pycache__" --exclude="*.pyc" --exclude=".git" "${INCLUDE_CODE[@]}"
echo "Created $OUT_CODE ($(du -h "$OUT_CODE" | cut -f1))"

INCLUDE_FULL=("${INCLUDE_CODE[@]}")
if [[ -d data/cifar-100-python ]]; then
  INCLUDE_FULL+=(data/cifar-100-python)
  echo "==> Packing full paper-v4 archive with pre-extracted CIFAR-100..."
  tar -czf "$OUT" --exclude="__pycache__" --exclude="*.pyc" --exclude=".git" "${INCLUDE_FULL[@]}"
  echo "Created $OUT ($(du -h "$OUT" | cut -f1))"
else
  echo "data/cifar-100-python not found; copying code-only to $OUT"
  cp "$OUT_CODE" "$OUT"
fi

echo ""
echo "Deployment Guide (Google Colab Pro A100):"
echo "1. Upload $OUT (or $OUT_CODE) to Google Drive: MyDrive/fedhep_paper_v4/"
echo "2. Open notebooks/fedhep_v4_paper_a100_colab.ipynb in Google Colab"
echo "3. Select Runtime -> Change runtime type -> A100 GPU"
echo "4. Choose TRACKS (e.g. '1,2,3,4,5' or per-track) and Run all cells."
