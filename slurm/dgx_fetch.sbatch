#!/bin/bash
# Caches the frames of REAL-Colon training videos at one per second on the local /tmp of dgx-H100-03
# (its /raid failed on 2026-12-05), CPU only. The archives are streamed and dropped, so 725 GB pass but only ~20 GB stay.
#
# Usage: sbatch --export=ALL,FETCH_UNITS="001-002 001-004 ..." slurm/dgx_fetch.sbatch
#        (FETCH_UNITS empty fetches every training unit)
#SBATCH --job-name=ftp-fetch
#SBATCH --partition=h100n3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --chdir=/home/user_gustavonovack/find-those-polyps
#SBATCH -o /home/user_gustavonovack/find-those-polyps/slurm-logs/%x-%j.out
#SBATCH -e /home/user_gustavonovack/find-those-polyps/slurm-logs/%x-%j.err
set -uo pipefail
echo "[job $SLURM_JOB_ID] $(hostname) start=$(date -Is)"
export FTP_SCRATCH=/tmp/$USER/ftp FTP_DATA=/tmp/$USER/ftp/data
source slurm/lib/env.sh || exit 1
CORPUS=/tmp/$USER/ftp-corpus
mkdir -p "$CORPUS" runs/units
t0=$(date +%s)
units=()
[ -n "${FETCH_UNITS:-}" ] && units=(--units $FETCH_UNITS)
uv run polyps-corpora fetch real-colon-train --fps 1 --workers 8 --root "$CORPUS" "${units[@]}"
status=$?
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "fetch:real-colon" "$(hostname)" "$(date -d @$t0 -Is)" "$(date -Is)" \
  "$(( $(date +%s) - t0 ))" "$status" >>runs/units/timing.tsv
uv run polyps-corpora list --root "$CORPUS"
echo "[job $SLURM_JOB_ID] end=$(date -Is) status=$status"
exit $status
