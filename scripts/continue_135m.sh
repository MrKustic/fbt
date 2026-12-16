#!/usr/bin/env bash
# Submit one Slurm array. Task i continues the same completed E0 as Ei.
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$repo"
export FBT_PYTHON="${FBT_PYTHON:-/data/shared/specdec_team/.venv/bin/python}"
export PYTHONPATH="$repo/src:$repo/.deps${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-6}"
mode=${1:---dry-run}
base_job=${BASE_JOB:-35945}
base_run=${BASE_RUN:-$repo/runs/s135/e0-1000000000-2gpu-m4-v1}
base_data=${BASE_DATA:-$repo/data/prepared/s135-fw-1000000000-fc9850df}
data=${FOLLOWUP_DATA:-$repo/data/prepared/s135-followup-35945-300m}
output=${FOLLOWUP_OUT:-$repo/runs/s135/from-35945-300m}
minutes=${MINUTES:-1200}
checkpoint="$base_run/equal_tokens.pt"
[[ "$base_job" =~ ^[1-9][0-9]*$ && "$minutes" =~ ^[1-9][0-9]*$ ]] || exit 2
cli=("$FBT_PYTHON" -m fbt_kv.cli --config-name scratch135)
common=(training.target_input_tokens=300000000 training.micro_batch_sequences=4
        training.peak_lr=0.0001 training.feedback_lr_multiplier=3.0
        "data.prepared_dir=$data" "data.exclude_train_dir=$base_data"
        data.fineweb_revision=fc9850dff5e2d0f8f776efe41b24a1c49556cfc5 data.test_input_tokens=1572864)
check=(training.world_size=1 "training.max_wall_seconds=$((minutes * 60))" "${common[@]}")
init=("training.init_checkpoint=$checkpoint")

case "$mode" in
  --prepare)
    "${cli[@]}" action=prepare_data "${check[@]}" "data.fineweb=$repo/data/raw/fineweb-edu/sample/10BT"
    exec "${cli[@]}" action=verify_data "${check[@]}" ;;
  --worker)
    index=${SLURM_ARRAY_TASK_ID:?Missing Slurm array task ID}
    [[ "$index" =~ ^[0-4]$ ]] || exit 2
    experiment="e$index"
    args=(--run --experiment "$experiment" --gpus 1 --out "$output/$experiment" --minutes "$minutes")
    if [[ "${2:-}" == resume ]]; then args+=(--resume); fi
    # A time-capped base may exit zero with only a partial snapshot.
    "${cli[@]}" action=check "experiment=$experiment" "${check[@]}" "${init[@]}"
    exec bash "$repo/scripts/pretrain_135m.sh" "${args[@]}" -- "${common[@]}" "${init[@]}" ;;
  --check|--dry-run|--submit|--resume) ;;
  *) echo "Usage: $0 --prepare|--check|--dry-run|--submit|--resume 0,2,4" >&2; exit 2 ;;
esac

dependency=()
if [[ -f "$checkpoint" ]]; then
  "${cli[@]}" action=check "${check[@]}" "${init[@]}"
else
  job=$(scontrol show job -o "$base_job")
  if [[ ! "$job" =~ JobState=(PENDING|RUNNING|COMPLETING)\  ||
        "$job" != *"StdOut=$(realpath -m "$base_run")/slurm/$base_job.log "* &&
        "$job" != *"StdOut=$base_run/slurm/$base_job.log "* ]]; then
    echo "Expected an active job writing $base_run/slurm/$base_job.log or a completed $checkpoint" >&2
    exit 1
  fi
  dependency=("--dependency=afterok:$base_job" --kill-on-invalid-dep=yes)
  "${cli[@]}" action=check "${check[@]}"
  echo "Waiting for $checkpoint. The worker will verify E0 status, budget and corpus identity."
fi

array=0-4
kind=fresh
if [[ "$mode" == --resume ]]; then
  array=${2:?List partial indices, for example 0,3}
  [[ "$array" =~ ^[0-4](,[0-4])*$ ]] || exit 2
  for index in ${array//,/ }; do
    [[ -s "$output/e$index/resume.pt" ]] || { echo "Missing e$index/resume.pt" >&2; exit 2; }
    [[ ! -e "$output/e$index/equal_tokens.pt" ]] || { echo "e$index already finished" >&2; exit 2; }
  done
  kind=resume
fi
export BASE_JOB="$base_job" BASE_RUN="$base_run" BASE_DATA="$base_data" FOLLOWUP_DATA="$data"
export FOLLOWUP_OUT="$output" MINUTES="$minutes"
printf -v wrapped '%q ' exec bash "$repo/scripts/continue_135m.sh" --worker "$kind"
submit=(sbatch --parsable --nodes=1 --ntasks=1 --cpus-per-task=6 --gres=gpu:1 --mem=48G
        "--array=$array" "${dependency[@]}" "--time=$minutes" --signal=B:USR1@240
        --job-name=s135-cont "--chdir=$repo" "--output=$output/slurm/%A_%a.log" "--wrap=$wrapped")
echo "E0–E4: one GPU per variant, independent tasks, output $output/e0 ... $output/e4"
case "$mode" in
  --check) exit 0 ;;
  --dry-run) printf '%q ' "${submit[@]}"; printf '\n'; exit 0 ;;
esac
mkdir -p "$output/slurm"
exec 9>"$output/.submit.lock"
flock -n 9 || { echo 'Submission already in progress' >&2; exit 1; }
if [[ "$kind" == fresh ]]; then
  if [[ -e "$output/array.id" ]] || compgen -G "$output/e[0-4]" >/dev/null; then
    echo "Existing submission or run in $output. Check array.id before retrying." >&2
    exit 1
  fi
fi
id=$("${submit[@]}")
echo "$id" >> "$output/array.id"
echo "Submitted array $id ($array). Inspect with squeue -r -j ${id%%;*}"
