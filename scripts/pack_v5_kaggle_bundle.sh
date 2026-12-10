#!/usr/bin/env bash
# Build the Dual-GPU (T4 x2) Kaggle Upload Bundle for FedHEP v5.1.
#   bash scripts/pack_v5_kaggle_bundle.sh [--with-data]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUT="fedhep_v5_kaggle_bundle.tar.gz"
STAGE_DIR="outputs/kaggle_stage"
WITH_DATA="${1:-}"

INCLUDE=(
  src
  scripts
  tests
  requirements.txt
  notebooks/fedhep_v5_kaggle_t4x2.ipynb
)

ABS_STAGE="$(pwd)/$STAGE_DIR"
STAGE_ITEMS=()
if [[ -d "$STAGE_DIR/seed_checkpoints" ]]; then
  echo "==> Including pre-completed seed checkpoints from $STAGE_DIR/seed_checkpoints"
  STAGE_ITEMS+=(seed_checkpoints)
fi
if [[ -d "$STAGE_DIR/baseline_anchors" ]]; then
  echo "==> Including read-only baseline anchors from $STAGE_DIR/baseline_anchors"
  STAGE_ITEMS+=(baseline_anchors)
fi

EXTRA_ARGS=()
if [[ ${#STAGE_ITEMS[@]} -gt 0 ]]; then
  EXTRA_ARGS+=(-C "$ABS_STAGE" "${STAGE_ITEMS[@]}")
fi

if [[ "$WITH_DATA" == "--with-data" && -d data/cifar-100-python ]]; then
  echo "==> Packing full Kaggle bundle with CIFAR-100 dataset..."
  tar -czf "$OUT" --exclude="__pycache__" --exclude="*.pyc" --exclude=".git" \
    "${INCLUDE[@]}" data/cifar-100-python "${EXTRA_ARGS[@]}"
else
  echo "==> Packing lightweight Kaggle bundle..."
  tar -czf "$OUT" --exclude="__pycache__" --exclude="*.pyc" --exclude=".git" \
    "${INCLUDE[@]}" "${EXTRA_ARGS[@]}"
fi

echo "Created $OUT ($(du -h "$OUT" | cut -f1))"
