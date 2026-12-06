#!/bin/bash
# Runs units of work on a machine outside Slurm (the standalone spark, 4090zscan), inside tmux.
#
# Usage: FTP_SCRATCH=~/ftp-scratch FTP_DATA=~/ftp-data scripts/host_units.sh UNIT [UNIT ...]
#        FTP_SCRATCH=... FTP_DATA=... scripts/host_units.sh fetch UNIT_ID [UNIT_ID ...]
#        FTP_SCRATCH=... FTP_DATA=... scripts/host_units.sh cost ENCODER [ENCODER ...]
set -uo pipefail
cd "$(dirname "$0")/.."
source slurm/lib/env.sh || exit 1
source slurm/lib/units.sh
mkdir -p runs/units
case ${1:-} in
  fetch)
    shift
    t0=$(date +%s); start=$(date -Is)
    uv run polyps-corpora fetch real-colon-train --fps 1 --workers "${FETCH_WORKERS:-8}" \
      --root "${FTP_CORPUS:-$FTP_DATA}" --units "$@"
    status=$?
    _timing runs/units "fetch:real-colon" "$(hostname)" "$start" "$(date -Is)" "$(( $(date +%s) - t0 ))" "$status"
    ;;
  cost)
    shift
    uv run polyps-cost "$@" --output runs/units/costs.csv
    ;;
  pretrain)
    # pretrain METHOD INIT (dinov2 or random); extra options of polyps-pretrain in PRETRAIN_ARGS
    run_pretrain "$2" "$3" "${GPU:-0}" "${FTP_PRETRAINED:-runs/pretraining}" "${FTP_CORPUS:-$FTP_DATA}"
    ;;
  *)
    export UNIT_WORKERS=${UNIT_WORKERS:-$(( $(nproc) / $# ))}
    for unit in "$@"; do run_unit "$unit" "${GPU:-0}" runs/units & done
    wait
    ;;
esac
