#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
mode="${1:-}"
case "$mode" in
  --dry-run|--check)
    exec bash scripts/run_pilot.sh "$@" ;;
  --submit)
    shift ;;
  *)
    printf 'Usage: %s --dry-run|--check|--submit [--out runs/pilot] [--total-hours 15|20] [Hydra overrides]\n' "$0" >&2
    exit 2 ;;
esac
cpus=6
hours=20
for ((i=1; i<=$#; i++)); do
    value="${!i}"
    case "$value" in
        --stage|--stage=*)
            printf 'This wrapper submits the complete pilot. Use run_pilot.sh for individual stages.\n' >&2
            exit 2 ;;
        --cpus-per-gpu)
            next=$((i + 1))
            cpus="${!next:-}" ;;
        --cpus-per-gpu=*)
            cpus="${value#*=}" ;;
        --total-hours)
            next=$((i + 1))
            hours="${!next:-}" ;;
        --total-hours=*)
            hours="${value#*=}" ;;
    esac
done
if [[ ! "$cpus" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Specify a positive --cpus-per-gpu.\n' >&2
    exit 2
fi
if [[ "$hours" != 15 && "$hours" != 20 ]]; then
    printf 'Use --total-hours 15 or 20.\n' >&2
    exit 2
fi
bash scripts/run_pilot.sh --check "$@"
mkdir -p runs/slurm
exec sbatch --job-name=fbt-pilot --nodes=1 --ntasks=1 --cpus-per-task="$((4 * cpus))" \
    --gres=gpu:4 --mem="${FBT_PILOT_MEMORY:-96G}" --time="$hours:00:00" \
    --output="$repo/runs/slurm/fbt-%j.log" --chdir="$repo" \
    scripts/run_pilot.sh --execute "$@"
