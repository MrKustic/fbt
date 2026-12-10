#!/usr/bin/env bash
set -euo pipefail
experiment="${1:?Usage: train_slurm.sh e0|e1|e2|e3|e4 [Hydra overrides]}"
shift
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
python="${FBT_PYTHON:-python}"
case "$experiment" in
  e0|e1|e2|e3) gpus=1; minutes=720; runner=() ;;
  e4) gpus=4; minutes=180; runner=(-m torch.distributed.run --standalone --nproc_per_node=4) ;;
  *) printf 'Unknown experiment %s\n' "$experiment" >&2; exit 2 ;;
esac
exec srun --nodes=1 --ntasks=1 --cpus-per-task="$((6 * gpus))" \
  --gres="gpu:${gpus}" --time="$minutes" --kill-on-bad-exit=1 \
  "$python" "${runner[@]}" -m fbt_kv.cli action=train "experiment=$experiment" "$@"
