#!/bin/bash
# Evaluation units only, for models already trained, on one GPU with a short time limit so the job
# can backfill into gaps of a busy queue. The exported backbones live on the /tmp of dgx-H100-03;
# on any other node only the .safetensors are pulled from there. Units run three at a time; units
# already DONE are skipped and --resume keeps rows already recorded, so a cut job can be resubmitted.
#
# Usage: UNITS="rc-cont-224-det-dino_natural ..." sbatch --export=ALL slurm/dgx_eval_units.sbatch
#SBATCH --job-name=ftp-eval
#SBATCH --partition=h100n3,h100n2,b200n1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --time=06:00:00
#SBATCH --chdir=/home/user_gustavonovack/find-those-polyps
#SBATCH -o /home/user_gustavonovack/find-those-polyps/slurm-logs/%x-%j.out
#SBATCH -e /home/user_gustavonovack/find-those-polyps/slurm-logs/%x-%j.err
set -uo pipefail
: "${UNITS:?space separated unit names}"
echo "[job $SLURM_JOB_ID] $(hostname) gpus=$CUDA_VISIBLE_DEVICES units=$UNITS start=$(date -Is)"
export FTP_SCRATCH=/tmp/$USER/ftp FTP_DATA=/tmp/$USER/ftp/data
source slurm/lib/env.sh || exit 1
source slurm/lib/units.sh
export RAID_ROOT=/tmp/$USER
source slurm/lib/raid.sh
OUT=/tmp/$USER/ftp/pretraining
raid_is_local || raid_pull ftp/pretraining/ "$OUT/" --include='*/' --include='*.safetensors' --exclude='*'
ls "$OUT"/*/*.safetensors || { echo "no backbones found"; exit 1; }
export FIND_THOSE_POLYPS_PRETRAINED=$OUT UNIT_WORKERS=6
read -r -a GPUS <<<"${CUDA_VISIBLE_DEVICES//,/ }"
read -r -a LIST <<<"$UNITS"
for ((i = 0; i < ${#LIST[@]}; i += 3)); do
  for unit in "${LIST[@]:i:3}"; do run_unit "$unit" "${GPUS[0]}" runs/units & done
  wait
done
echo "[job $SLURM_JOB_ID] end=$(date -Is)"
