#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
exec "${FBT_PYTHON:-python}" -m fbt_kv.pilot "$@"
