#!/bin/bash
# Issue 8 on the DGX with an explicit plan per GPU. Each GPU runs its chain of pretraining runs one
# after the other; as soon as a run ends, its six evaluation units (every task at 224 pixels, the
# dense tasks at 448) start on the same GPU, three at a time, beside the next training.
#
# PLAN: chains separated by "|", one per GPU, each a comma list of METHOD[:BATCH]. A batch other
# than the recipe's 256 scales the learning rate as the recipe does (rates are per 256 frames).
# PRETRAIN_SEED other than 0 trains replicates named ...-seedN and evaluates them as such.
# PRETRAIN_CORPORA with PRETRAIN_PREFIX (model names PREFIX-vitb14-METHOD) and EVAL_SUFFIX (the
# factory suffix in encoders/realcolon.py, e.g. _natural) trains on other corpora (controls), with
# CORPUS_ROOT and EXPECTED (unit, frames, checksum, stride per line) for the integrity gate.
# Plan items are METHOD[:BATCH[:STEPS_PER_EPOCH]], the steps fixed to match another run.
# Pass PLAN through the environment, since sbatch --export splits on commas:
#   INIT=dinov2 PLAN="dino:128|moco,mae" sbatch -p h100n3 --gres=gpu:2 --export=ALL slurm/dgx_pretrain.sbatch
#
# The corpus is never downloaded here: units arrive by verified copy (one writer per unit), and
# training starts only once all 48 units are present and every frame count matches the card.
#SBATCH --job-name=ftp-pretrain
#SBATCH --partition=h100n3,h100n2,b200n1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=2-00:00:00
#SBATCH --chdir=/home/user_gustavonovack/find-those-polyps
#SBATCH -o /home/user_gustavonovack/find-those-polyps/slurm-logs/%x-%j.out
#SBATCH -e /home/user_gustavonovack/find-those-polyps/slurm-logs/%x-%j.err
set -uo pipefail
: "${INIT:?dinov2 or random}" "${PLAN:?chains per GPU, e.g. dino:128|moco,mae}"
echo "[job $SLURM_JOB_ID] $(hostname) gpus=$CUDA_VISIBLE_DEVICES init=$INIT plan=$PLAN start=$(date -Is)"
export FTP_SCRATCH=/tmp/$USER/ftp FTP_DATA=/tmp/$USER/ftp/data
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source slurm/lib/env.sh || exit 1
source slurm/lib/units.sh
export RAID_ROOT=/tmp/$USER
source slurm/lib/raid.sh
CORPUS=${CORPUS_ROOT:-/tmp/$USER/ftp-corpus}
D=$CORPUS/corpora/${PRETRAIN_CORPORA:-real-colon-train}
EXPECTED=${EXPECTED:-slurm/lib/expected_units.txt}
NUNITS=$(grep -c . "$EXPECTED")

# Wait for every unit, pulled from dgx-H100-03 when running elsewhere.
until [ "$(ls "$D"/.complete/*.json 2>/dev/null | wc -l)" -ge "$NUNITS" ]; do
  raid_is_local || raid_pull "${CORPUS#/tmp/$USER/}/" "$CORPUS/" >/dev/null
  echo "[wait] $(ls "$D"/.complete/*.json 2>/dev/null | wc -l) of $NUNITS units $(date -Is)"
  sleep 120
done
# Integrity gate: every unit holds exactly the frames the card keeps, with no partial file.
bad=0
while read -r unit n sum stride; do
  got=$(ls "$D/$unit" 2>/dev/null | grep -ciE '\.jpe?g$')
  part=$(ls "$D/$unit" 2>/dev/null | grep -c '\.part$')
  if [ "$got" != "$n" ] || [ "$part" != 0 ] || ! grep -q "\"$sum\"" "$D/.complete/$unit.json"; then
    echo "[integrity] BAD $unit: $got of $n frames, $part partial files"; bad=1
  fi
done < "$EXPECTED"
[ "$bad" = 0 ] || { echo "[integrity] corpus incomplete, not training"; exit 1; }
echo "[integrity] $NUNITS units, every frame count matches the card $(date -Is)"
uv run polyps-data check "$D" --output "runs/units/corpus-check-$SLURM_JOB_ID.csv" \
  >"runs/units/corpus-check-$SLURM_JOB_ID.log" 2>&1 &

read -r -a GPUS <<<"${CUDA_VISIBLE_DEVICES//,/ }"
IFS='|' read -r -a CHAINS <<<"$PLAN"
OUT=/tmp/$USER/ftp/pretraining
export FIND_THOSE_POLYPS_PRETRAINED=$OUT
export PRETRAIN_WORKERS=$(( SLURM_CPUS_PER_TASK / ${#CHAINS[@]} / 2 ))
export UNIT_WORKERS=4
tag=cont; [ "$INIT" = random ] && tag=scratch

evaluate() {  # method gpu: six units, three at a time
  local group unit
  for group in "224-cls 224-ord 224-seg" "224-det 448-seg 448-det"; do
    for unit in $group; do run_unit "rc-$tag-$unit-$1" "$2" runs/units & done
    wait
  done
}

chain() {  # gpu "method[:batch],method[:batch]"
  local gpu=$1 item method batch name s="" r=""
  [ "$INIT" = random ] && s=-scratch
  for item in ${2//,/ }; do
    IFS=: read -r method batch steps <<<"$item"; batch=${batch:-256}
    PRETRAIN_ARGS="--batch-size $batch${steps:+ --steps-per-epoch $steps}" \
      run_pretrain "$method" "$INIT" "$gpu" "$OUT" "$CORPUS"
    r=""; [ "${PRETRAIN_SEED:-0}" != 0 ] && r=-seed$PRETRAIN_SEED
    name=${PRETRAIN_PREFIX:-realcolon}-vitb14-$method$s$r
    if [ -f "$OUT/$name/$name.safetensors" ]; then
      raid_push "$OUT/$name/$name.safetensors" "ftp-pretraining/$name/" >/dev/null
      evaluate "$method${EVAL_SUFFIX:-}${r//-/_}" "$gpu" &
    else
      echo "[chain] $name produced no backbone, skipping its evaluation"
    fi
  done
  wait
}

for i in "${!CHAINS[@]}"; do
  chain "${GPUS[$(( i % ${#GPUS[@]} ))]}" "${CHAINS[$i]}" &
done
wait
cat "$OUT/timing.tsv" >>runs/units/timing.tsv 2>/dev/null
echo "[job $SLURM_JOB_ID] end=$(date -Is)"
