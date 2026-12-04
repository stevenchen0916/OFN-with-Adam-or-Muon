#!/usr/bin/env bash
# Submit exactly one independent Slurm job.
set -euo pipefail
cd "$(dirname "$0")"
pde=${1:-}
part=${2:-}
usage() {
  echo 'Usage: bash submit.sh heat|burgers smoke|fresh|select'
  echo '       bash submit.sh heat|burgers matched|tune|joint|raw|gate|long BATCH'
  echo '       bash submit.sh heat|burgers score matched|joint|raw|gate|long'
  echo '       bash submit.sh heat|burgers list'
}
case "$pde" in heat|burgers) ;; *) usage; exit 2 ;; esac
if [[ "$part" == list ]]; then
  for item in matched tune raw gate long joint; do
    if [[ "$item" == joint && ! -f "revision_runs/$pde/selection.json" ]]; then
      echo "joint: available after select"; continue
    fi
    n=$(python3 revision/experiment.py "$pde" "$item" --count)
    echo "$item: $n runs, batches 0..$(((n-1)/4))"
  done
  exit 0
fi
arg=${3:-}
case "$part" in
  smoke|select) [[ -z "$arg" ]] || { usage; exit 2; } ;;
  fresh) [[ "$pde" == heat && -z "$arg" ]] || { usage; exit 2; } ;;
  score) case "$arg" in matched|joint|raw|gate|long) ;; *) usage; exit 2 ;; esac ;;
  matched|tune|joint|raw|gate|long)
    n=$(python3 revision/experiment.py "$pde" "$part" --count)
    if ! [[ "$arg" =~ ^(0|[1-9][0-9]*)$ ]] || (( arg*4 >= n )); then
      echo "Specify one batch number between 0 and $(((n-1)/4))"; exit 2
    fi ;;
  *) usage; exit 2 ;;
esac
mkdir -p logs
name="ofn-${pde}-${part}${arg:+-$arg}"
id=$(sbatch --parsable --export=ALL --chdir="$PWD" --job-name="$name" --output="$PWD/logs/%x-%j.log" --error="$PWD/logs/%x-%j.log" revision/one.slurm "$pde" "$part" "$arg")
id=${id%%;*}
echo "Job $id; log: $PWD/logs/$name-$id.log"
printf '%s\t%s\n' "$id" "$name" >> logs/submitted.tsv
