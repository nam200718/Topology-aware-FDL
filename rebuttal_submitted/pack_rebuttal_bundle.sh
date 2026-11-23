#!/usr/bin/env bash
# Package the isolated Submitted FedHEP (topo) AAMAS rebuttal bundle.
# Outputs tarballs strictly inside rebuttal_submitted/:
#   bash rebuttal_submitted/pack_rebuttal_bundle.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUT_CODE="rebuttal_submitted/fedhep_rebuttal_submitted_code_only.tar.gz"
OUT_FULL="rebuttal_submitted/fedhep_rebuttal_submitted_bundle.tar.gz"

shopt -s nullglob
REBUTTAL_PY=(rebuttal_submitted/*.py)
REBUTTAL_NB=(rebuttal_submitted/*.ipynb)
shopt -u nullglob

INCLUDE_CODE=(
  src
  scripts/run_paper_v4_benchmark.py
  requirements.txt
  "${REBUTTAL_PY[@]}"
  "${REBUTTAL_NB[@]}"
)

echo "==> Packing isolated submitted-FedHEP rebuttal code-only archive..."
tar -czf "$OUT_CODE" \
  --exclude="__pycache__" \
  --exclude="*.pyc" \
  --exclude=".git" \
  --exclude="rebuttal_submitted/*.tar.gz" \
  "${INCLUDE_CODE[@]}"
echo "Created $OUT_CODE ($(du -h "$OUT_CODE" | cut -f1))"

INCLUDE_FULL=("${INCLUDE_CODE[@]}")
if [[ -d data/cifar-100-python ]]; then
  INCLUDE_FULL+=(data/cifar-100-python)
  echo "==> Packing full submitted-FedHEP rebuttal archive with pre-extracted CIFAR-100..."
  tar -czf "$OUT_FULL" \
    --exclude="__pycache__" \
    --exclude="*.pyc" \
    --exclude=".git" \
    --exclude="rebuttal_submitted/*.tar.gz" \
    "${INCLUDE_FULL[@]}"
  echo "Created $OUT_FULL ($(du -h "$OUT_FULL" | cut -f1))"
else
  echo "data/cifar-100-python not found; copying code-only archive to $OUT_FULL"
  cp "$OUT_CODE" "$OUT_FULL"
fi

echo ""
echo "Next steps (separate Drive folder — untouched from FedHEP v4):"
echo "1. Upload $OUT_FULL (or $OUT_CODE) and rebuttal_submitted/fedhep_rebuttal_submitted_l4_colab.ipynb"
echo "   to Google Drive: MyDrive/fedhep_aamas_rebuttal/"
echo "2. Open fedhep_rebuttal_submitted_l4_colab.ipynb in Colab (L4 GPU) and Run all cells."
