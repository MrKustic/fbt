#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'HELP'
Usage: pretrain_135m.sh --check|--dry-run|--profile|--run|--submit
  [--resume] [--experiment e0..e4] [--gpus 1|2|4] [--out DIR]
  [--minutes 1200] [--gres gpu] [--partition NAME] [-- HYDRA_OVERRIDES...]
--profile and --run use an existing Slurm allocation.
HELP
}

mode="${1:-}"
case "$mode" in
  --check|--dry-run|--profile|--run|--submit|--worker) shift ;;
  -h|--help|'') usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
launcher="$repo/scripts/pretrain_135m.sh"
if [[ "$mode" == --worker ]]; then
  mode=--run
fi
experiment=e0
gpus=4
out=''
minutes=1200
gres=gpu
partition=''
resume=0
while (($#)); do
  case "$1" in
    --resume) resume=1; shift ;;
    --experiment) experiment="${2:?Missing experiment}"; shift 2 ;;
    --gpus) gpus="${2:?Missing GPU count}"; shift 2 ;;
    --out) out="${2:?Missing output}"; shift 2 ;;
    --minutes) minutes="${2:?Missing time in minutes}"; shift 2 ;;
    --gres) gres="${2:?Missing GRES type}"; shift 2 ;;
    --partition) partition="${2:?Missing partition}"; shift 2 ;;
    --) shift; break ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done
case "$experiment" in e0|e1|e2|e3|e4) ;; *) printf 'Select e0..e4\n' >&2; exit 2 ;; esac
case "$gpus" in 1|2|4) ;; *) printf 'Select 1, 2 or 4 GPUs\n' >&2; exit 2 ;; esac
if [[ ! "$minutes" =~ ^[1-9][0-9]*$ ]]; then printf 'Select positive minutes\n' >&2; exit 2; fi

extra=("$@")
for argument in "${extra[@]}"; do
  case "$argument" in
    action=*|experiment=*|out=*|profile=*|training.world_size=*|training.resume=*|training.max_wall_seconds=*|--*)
      printf 'Use launcher options for %s\n' "$argument" >&2; exit 2 ;;
    training.measure_steps=*)
      if [[ "$mode" != --profile ]]; then printf 'Use --profile to measure steps\n' >&2; exit 2; fi ;;
  esac
done
if [[ "$mode" == --profile && "$resume" == 1 ]]; then printf 'Use a fresh profile directory\n' >&2; exit 2; fi

cd -- "$repo"
out="${out:-runs/s135/$experiment}"
[[ "$out" == /* ]] || out="$repo/$out"
python="${FBT_PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
cli=(-m fbt_kv.cli --config-name scratch135)
common=("experiment=$experiment" "out=$out" "training.world_size=$gpus" "training.max_wall_seconds=$((minutes * 60))")
if [[ "$resume" == 1 ]]; then
  [[ -f "$out/resume.pt" ]] || { printf 'Missing %s/resume.pt\n' "$out" >&2; exit 2; }
  common+=("training.resume=$out/resume.pt")
fi
allocation=(--nodes=1 --ntasks=1 --ntasks-per-node=1 --cpus-per-task="$((gpus * 6))" "--gres=$gres:$gpus")
if [[ -n "$partition" ]]; then allocation+=("--partition=$partition"); fi
worker=(bash "$launcher" --worker --experiment "$experiment" --gpus "$gpus" --out "$out"
  --minutes "$minutes" --gres "$gres")
if [[ "$resume" == 1 ]]; then worker+=(--resume); fi
worker+=(-- "${extra[@]}")
printf -v wrapped '%q ' exec "${worker[@]}"
submit=(sbatch "${allocation[@]}" "--mem=${FBT_MEM:-64G}" "--time=$minutes" --signal=B:USR1@240
  "--job-name=s135-$experiment" "--chdir=$repo" "--output=$out/slurm/%j.log" "--wrap=$wrapped")

if [[ "$mode" == --check || "$mode" == --dry-run || "$mode" == --submit ]]; then
  "$python" "${cli[@]}" action=check "${common[@]}" "${extra[@]}"
fi
case "$mode" in
  --check) exit 0 ;;
  --dry-run) printf '%q ' "${submit[@]}"; printf '\n'; exit 0 ;;
  --submit) mkdir -p -- "$out/slurm"; exec "${submit[@]}" ;;
esac

[[ -n "${SLURM_JOB_ID:-}" ]] || { printf 'Run this mode inside salloc or use --submit\n' >&2; exit 2; }
if [[ "$mode" == --profile ]]; then common+=(training.measure_steps=50); fi
command=(srun --nodes=1 --ntasks=1 --ntasks-per-node=1 --cpus-per-task="$((gpus * 6))"
  "--gres=$gres:$gpus" --kill-on-bad-exit=1 "$python" -m torch.distributed.run
  --standalone "--nproc-per-node=$gpus" "${cli[@]}" action=train "${common[@]}" "${extra[@]}")

# Batch-only signals let the ranks finish the current update before torchrun exits.
mkdir -p -- "$out"
signal_dir="$(mktemp -d -- "$out/.signals.XXXXXXXX")"
export FBT_STOP_FILE="$signal_dir/stop"
notified=0
trap 'notified=1; touch -- "$FBT_STOP_FILE"' USR1 TERM
trap 'rm -f -- "$FBT_STOP_FILE"; rmdir -- "$signal_dir"' EXIT
"${command[@]}" &
child=$!
while true; do
  notified=0
  status=0
  wait "$child" || status=$?
  if (( ! notified )); then exit "$status"; fi
done
