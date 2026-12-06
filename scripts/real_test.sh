#!/bin/bash
# Production-condition test of one pretraining method inside a waiting job: batch 256, the
# production loader workers, a few dozen steps on the cached units. Reports seconds per step and
# peak memory (GPU memory where nvidia-smi gives it, else the drop of MemAvailable, since the GB10
# shares it with the CPU). Writes only under OUT, never where the real runs write.
# Usage: real_test.sh METHOD GPU CORPUS_ROOT OUT WORKERS
set -uo pipefail
METHOD=$1 GPU=$2 ROOT=$3 OUT=$4 WORKERS=$5
cd "$(dirname "$0")/.."
source slurm/lib/env.sh || exit 1
mkdir -p "$OUT"
LOG=$OUT/$METHOD.log
peak_gpu=0
A0=$(awk '/MemAvailable/ {print $2}' /proc/meminfo); peak_host=0
( while sleep 2; do
    g=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | tr -dc 0-9)
    a=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
    echo "$g $(( (A0 - a) / 1024 ))"
    # Guard below the watchdog of the host job, so a test never gets the real job cancelled.
    if [ -n "${GUARD_MIB:-}" ] && (( (A0 - a) / 1024 > GUARD_MIB )); then
      pkill -u "$USER" -f "realtest-$METHOD"; echo "GUARD tripped" >&2
    fi
  done ) >"$OUT/$METHOD.mem" &
W=$!
t0=$(date +%s)
# A test always starts fresh: the trainer would otherwise resume a previous test's checkpoint.
rm -rf "$OUT/realtest-$METHOD"
CUDA_VISIBLE_DEVICES=$GPU uv run python scripts/smoke_pretrain.py "$ROOT" "$METHOD" \
  --name "realtest-$METHOD" --output "$OUT/realtest-$METHOD" --root "$ROOT" --no-stream \
  --epochs 1 --steps-per-epoch 30 --batch-size "${BATCH:-256}" --workers "$WORKERS" --log-every 5 >"$LOG" 2>&1
status=$?
kill $W 2>/dev/null
gpu_peak=$(awk '$1 != "" {if ($1 > m) m = $1} END {print m + 0}' "$OUT/$METHOD.mem")
host_peak=$(awk '{if ($2 > m) m = $2} END {print m + 0}' "$OUT/$METHOD.mem")
secs=$(grep -o "seconds=[0-9.]*" "$LOG" | tail -1 | cut -d= -f2)
echo "RESULT $METHOD status=$status wall=$(( $(date +%s) - t0 ))s epoch_seconds=$secs steps=30 gpu_peak_MiB=$gpu_peak host_drop_MiB=$host_peak"
grep -E "Error|Traceback|nan|NaN" "$LOG" | head -5
