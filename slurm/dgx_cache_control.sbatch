#!/bin/bash
# Caches the natural-control corpus (Places365 validation and Imagenette) on the /tmp of
# dgx-H100-03 from the archives already downloaded there, which the reader verifies against their
# MD5 pins, then checks every image count and runs two CPU steps of DINO and MoCo on it, so that
# the control training that depends on this job never starts on a broken corpus. CPU only.
#SBATCH --job-name=ftp-cache-ctl
#SBATCH --partition=h100n3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --chdir=/home/user_gustavonovack/find-those-polyps
#SBATCH -o /home/user_gustavonovack/find-those-polyps/slurm-logs/%x-%j.out
#SBATCH -e /home/user_gustavonovack/find-those-polyps/slurm-logs/%x-%j.err
set -uo pipefail
echo "[job $SLURM_JOB_ID] $(hostname) start=$(date -Is)"
export FTP_SCRATCH=/tmp/$USER/ftp FTP_DATA=/tmp/$USER/ftp/data
source slurm/lib/env.sh || exit 1
ROOT=/tmp/$USER/ftp-control
D=$ROOT/corpora/natural-control
uv run polyps-corpora fetch natural-control --root "$ROOT" --workers 2 || { echo "FETCH FAILED"; exit 1; }
bad=0
while read -r unit n sum stride; do
  got=$(ls "$D/$unit" 2>/dev/null | grep -ciE '\.jpe?g$')
  if [ "$got" != "$n" ] || ! grep -q "\"$sum\"" "$D/.complete/$unit.json"; then
    echo "[integrity] BAD $unit: $got of $n images"; bad=1
  else
    echo "[integrity] $unit: $got images"
  fi
done < slurm/lib/expected_natural.txt
[ "$bad" = 0 ] || exit 1
S=/tmp/$USER/ftp-smoke-ctl
rm -rf "$S"
for m in dino moco; do
  uv run python scripts/smoke_pretrain.py "$ROOT" "$m" --corpora natural-control --root "$ROOT" \
    --name "ctltest-$m" --output "$S/ctltest-$m" --no-stream --device cpu --epochs 1 \
    --steps-per-epoch 2 --batch-size 4 --workers 2 --log-every 1 >"$S-$m.log" 2>&1
  grep -q "epoch finished" "$S-$m.log" || { echo "SMOKE $m FAILED"; tail -n 20 "$S-$m.log"; exit 1; }
  echo "[smoke] $m: $(grep -o 'loss=[0-9.]*' "$S-$m.log" | tail -1)"
done
echo "CONTROL CORPUS OK $(date -Is)"
