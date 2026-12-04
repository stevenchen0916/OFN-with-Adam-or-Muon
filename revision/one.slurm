#!/usr/bin/env bash
#SBATCH --partition=T1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
pde=$1; part=$2; arg=${3:-}
echo "job=$SLURM_JOB_ID host=$(hostname) cwd=$PWD pde=$pde experiment=$part batch_or_target=$arg"
export DDE_BACKEND=pytorch CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export MPLCONFIGDIR="$PWD/.mplcache"
mkdir -p "$MPLCONFIGDIR" logs
source revision/python_env.sh
py=$(choose_python)
echo "Training Python: $py"
run() { "$py" revision/experiment.py "$pde" "$@"; }
case "$part" in
  fresh) "$py" revision/fresh_heat.py original ;;
  select) run select ;;
  score) run "$arg" --score ;;
  smoke)
    n=$(run smoke --count)
    for ((i=0; i<n; i++)); do run smoke --index "$i"; done ;;
  *)
    n=$(run "$part" --count)
    first=$((arg*4))
    pids=()
    for ((i=first; i<first+4 && i<n; i++)); do
      run "$part" --index "$i" > "logs/$SLURM_JOB_ID-worker-$i.log" 2>&1 &
      pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if (( failed )); then tail -n 15 logs/"$SLURM_JOB_ID"-worker-*.log >&2; exit 1; fi ;;
esac
echo "Completed $pde $part $arg"
