#!/bin/bash
# Issue 8 on one DGX Spark of laudite: pretrains the ViT-B/14 on REAL-Colon with the methods given,
# one after the other on the single GB10 (memory is shared by CPU and GPU, so two trainings at
# once would risk the node), then evaluates every trained encoder, every task at 224 pixels and
# the dense tasks at 448, as units side by side.
#
# The corpus is cached under /beegfs/home/$USER/ftp-corpus by verified copy.
# Usage: METHODS="moco" INIT=dinov2 PRETRAIN_SEED=1 sbatch --export=ALL slurm/laudite_pretrain.sbatch
#SBATCH --job-name=ftp-pretrain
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
: "${METHODS:?methods to train, e.g. dino moco}" "${INIT:=dinov2}"
echo "[job $SLURM_JOB_ID] $(hostname) methods=$METHODS init=$INIT start=$(date -Is)" >&2

# Memory watchdog: Slurm does not enforce --mem here.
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
CORPUS=/beegfs/home/$USER/ftp-corpus
OUT=/beegfs/home/$USER/ftp-pretraining
export PRETRAIN_WORKERS=16
# The corpus arrives by verified copy (one writer per unit); nothing is downloaded here.
D=$CORPUS/corpora/real-colon-train
until [ "$(ls "$D"/.complete/*.json 2>/dev/null | wc -l)" -ge 48 ]; do
  echo "[wait] $(ls "$D"/.complete/*.json 2>/dev/null | wc -l) of 48 units cached $(date -Is)" >&2
  sleep 120
done
# Integrity gate: every unit holds exactly the frames the card keeps, with no partial file.
bad=0
while read -r unit n sum stride; do
  got=$(ls "$D/$unit" 2>/dev/null | grep -cE "^${unit}_[0-9]+(\.0)?\.jpg$")
  part=$(ls "$D/$unit" 2>/dev/null | grep -c '\.part$')
  if [ "$got" != "$n" ] || [ "$part" != 0 ] || ! grep -q "\"$sum\"" "$D/.complete/$unit.json"; then
    echo "[integrity] BAD $unit: $got of $n frames" >&2; bad=1
  fi
done < slurm/lib/expected_units.txt
[ "$bad" = 0 ] || { echo "[integrity] corpus incomplete, not training" >&2; exit 1; }
echo "[integrity] 48 units, every frame count matches the card $(date -Is)" >&2

# PRETRAIN_SEED other than 0 trains replicates named ...-seedN; METHOD:BATCH sets a batch.
r=""; [ "${PRETRAIN_SEED:-0}" != 0 ] && r=_seed$PRETRAIN_SEED
for item in $METHODS; do
  method=${item%%:*}; batch=256; [ "$item" != "$method" ] && batch=${item#*:}
  # Production-condition test first: 30 steps at the real batch, or no long run.
  BATCH=$batch GUARD_MIB=92000 bash scripts/real_test.sh "$method" 0 "$CORPUS" "/beegfs/home/$USER/ftp-smoke" 16 >&2
  tail -n 3 "/beegfs/home/$USER/ftp-smoke/$method.log" >&2
  if ! grep -q "epoch finished" "/beegfs/home/$USER/ftp-smoke/$method.log"; then
    echo "[test] $method failed its 30 step test at batch $batch, not training" >&2; continue
  fi
  PRETRAIN_ARGS="--batch-size $batch" run_pretrain "$method" "$INIT" 0 "$OUT" "$CORPUS"
done
cat "$OUT/timing.tsv" >>runs/units/timing.tsv 2>/dev/null

export FIND_THOSE_POLYPS_PRETRAINED=$OUT BS224=128 BS448=32
tag=cont; [ "$INIT" = random ] && tag=scratch
export UNIT_WORKERS=6
# Three evaluations at a time keep the shared memory of the node safe.
for item in $METHODS; do
  method=${item%%:*}
  for group in "224-cls 224-ord 224-seg" "224-det 448-seg 448-det"; do
    # Wait for these units only: a bare wait would also wait for the memory watchdog forever.
    pids=()
    for unit in $group; do run_unit "rc-$tag-$unit-$method$r" 0 runs/units & pids+=($!); done
    wait "${pids[@]}"
  done
done
echo "[job $SLURM_JOB_ID] end=$(date -Is)" >&2
