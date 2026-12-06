#!/bin/bash
# Runs units of work of the benchmark on one DGX Spark of the laudite cluster (aarch64, GB10 with
# memory shared between CPU and GPU), side by side on its single GPU.
#
# Usage: sbatch --export=ALL,UNITS="vitg-224-cls" slurm/laudite_units.sbatch
#SBATCH --job-name=ftp-units
#SBATCH --account=default
#SBATCH --partition=hpc-spark-45
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=97G
#SBATCH --time=2-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --chdir=/beegfs/home/user_gustavonovack/find-those-polyps
#SBATCH -o /beegfs/home/user_gustavonovack/find-those-polyps/slurm-logs/%x-%j.out
#SBATCH -e /beegfs/home/user_gustavonovack/find-those-polyps/slurm-logs/%x-%j.err
set -uo pipefail
: "${UNITS:?space separated unit names}"
echo "[job $SLURM_JOB_ID] $(hostname) $(uname -m) units=$UNITS start=$(date -Is)" >&2

# Memory watchdog: Slurm does not enforce --mem here. The node is exclusive, so the limit is the
# memory of the node minus a margin (CPU and GPU share it).
LIMITE_KB=$((108 * 1024 * 1024))
A0=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
( while sleep 5; do
    A=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
    if (( A0 - A > LIMITE_KB )); then
      echo "[vigia] $(( (A0 - A) / 1024 ))M > limit; cancelling" >&2
      scancel "$SLURM_JOB_ID"; exit
    fi
  done ) &
WATCHDOG=$!
trap 'kill $WATCHDOG 2>/dev/null' EXIT

export FTP_SCRATCH=/beegfs/home/$USER/ftp-scratch FTP_DATA=/beegfs/home/$USER/ftp-data
source slurm/lib/env.sh || exit 1
source slurm/lib/units.sh
export UNIT_WORKERS=$(( 20 / $(wc -w <<<"$UNITS") ))
export BS224=${BS224:-128} BS448=${BS448:-32}
# Wait for the units only: a bare wait would also wait for the memory watchdog forever.
pids=()
for unit in $UNITS; do run_unit "$unit" 0 runs/units & pids+=($!); done
wait "${pids[@]}"
echo "[job $SLURM_JOB_ID] end=$(date -Is)" >&2
