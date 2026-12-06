#!/bin/bash
# Runs units of work of the benchmark side by side on the DGX cluster, spread over the GPUs of the
# job (several per GPU when there are more units than GPUs). Units are listed in slurm/lib/units.sh.
#
# Usage: sbatch --export=ALL,UNITS="vitg-224-det vitg-448-seg vitg-448-det" slurm/dgx_units.sbatch
#        sbatch --gres=gpu:1 --export=ALL,UNITS="vitg-224-ord" slurm/dgx_units.sbatch
#SBATCH --job-name=ftp-units
#SBATCH --partition=h100n3,h100n2,b200n1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=2-00:00:00
#SBATCH --chdir=/home/user_gustavonovack/find-those-polyps
#SBATCH -o /home/user_gustavonovack/find-those-polyps/slurm-logs/%x-%j.out
#SBATCH -e /home/user_gustavonovack/find-those-polyps/slurm-logs/%x-%j.err
set -uo pipefail
: "${UNITS:?space separated unit names}"
echo "[job $SLURM_JOB_ID] $(hostname) gpus=$CUDA_VISIBLE_DEVICES units=$UNITS start=$(date -Is)"

# /raid is ours only on dgx-H100-03, so environment and datasets live on the local /tmp of the node.
export FTP_SCRATCH=/tmp/$USER/ftp FTP_DATA=/tmp/$USER/ftp/data
source slurm/lib/env.sh || exit 1
source slurm/lib/units.sh

read -r -a GPUS <<<"${CUDA_VISIBLE_DEVICES//,/ }"
export UNIT_WORKERS=$(( SLURM_CPUS_PER_TASK / $(wc -w <<<"$UNITS") ))
i=0
for unit in $UNITS; do
  run_unit "$unit" "${GPUS[$(( i % ${#GPUS[@]} ))]}" runs/units &
  i=$(( i + 1 ))
done
wait
echo "[job $SLURM_JOB_ID] end=$(date -Is)"
