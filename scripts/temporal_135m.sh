#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$repo"
export PYTHONPATH="$repo/src:$repo/.deps${PYTHONPATH:+:$PYTHONPATH}"
export FBT_PYTHON="${FBT_PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$FBT_PYTHON" -m fbt_kv.temporal_series "$@"
