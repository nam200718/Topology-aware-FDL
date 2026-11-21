#!/usr/bin/env bash
# Build the Lean FedHEP v4 ResNet-9 experiment bundle for Colab A100 / Kaggle.
#   bash scripts/pack_v4_resnet9_bundle.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUT="fedhep_v4_resnet9_bundle.tar.gz"
OUT_CODE="fedhep_v4_resnet9_code_only.tar.gz"

INCLUDE_CODE=(src scripts tests requirements.txt
              notebooks/fedhep_v4_resnet9_a100_colab.ipynb notebooks/fedhep_v4_resnet9_kaggle.ipynb)

echo "==> Packing code-only archive..."
tar -czf "$OUT_CODE" --exclude="__pycache__" --exclude="*.pyc" --exclude=".git" "${INCLUDE_CODE[@]}"
echo "Created $OUT_CODE ($(du -h "$OUT_CODE" | cut -f1))"

INCLUDE_FULL=("${INCLUDE_CODE[@]}")
if [[ -d data/cifar-100-python ]]; then
  INCLUDE_FULL+=(data/cifar-100-python)
  echo "==> Packing full archive with pre-extracted CIFAR-100..."
  tar -czf "$OUT" --exclude="__pycache__" --exclude="*.pyc" --exclude=".git" "${INCLUDE_FULL[@]}"
  echo "Created $OUT ($(du -h "$OUT" | cut -f1))"
else
  echo "data/cifar-100-python not found; copying code-only to $OUT"
  cp "$OUT_CODE" "$OUT"
fi

echo ""
echo "Deployment Guide:"
echo "1. Colab Pro (A100 Recommended):"
echo "   - Copy $OUT (or $OUT_CODE) to Google Drive in: MyDrive/fedhep_resnet9/"
echo "   - Open notebooks/fedhep_v4_resnet9_a100_colab.ipynb in Google Colab"
echo "   - Select Runtime -> Change runtime type -> A100 GPU (or L4 GPU)"
echo "   - Run all cells."
echo "2. Kaggle:"
echo "   - Upload $OUT as a Kaggle Dataset"
echo "   - Open notebooks/fedhep_v4_resnet9_kaggle.ipynb, set Accelerator to GPU T4 x2, and Commit."

