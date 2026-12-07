#!/usr/bin/env bash
set -euo pipefail
RELEASE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"

exec "${PYTHON_BIN:-python}" "$RELEASE_ROOT/tools/run.py" \
  --dataset dl3dv --mode infer \
  --output-dir "$RELEASE_ROOT/runs/dl3dv10k" \
  "$@"
