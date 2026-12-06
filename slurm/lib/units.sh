# shellcheck shell=bash
# Units of work: one encoder set, one task family, one process, on any host.
#
#   run_unit NAME GPU OUTROOT    evaluate one unit on one GPU
#   run_pretrain METHOD INIT GPU OUTDIR CORPUS_ROOT
#
# Every unit writes under OUTROOT/NAME its own leaderboard, a copy of the published one so that
# --resume adds only its rows, its per image records and its log. A line of timing per unit and
# per pretraining run goes to OUTROOT/timing.tsv, which the user asked for. A unit that finished
# leaves DONE and is skipped when run again, so a unit can be moved between hosts.
#
# Unit names:
#   vitg-SIZE-FAMILY          DINOv2 ViT-g/14 (issue 28)
#   rc-INIT-SIZE-FAMILY       the three ViT-B/14 pretrained on REAL-Colon (issue 8),
#                             INIT cont (continued from DINOv2) or scratch
#   rc-INIT-SIZE-FAMILY-METHOD  one of them only, METHOD dino, mae or moco, or a replicate
#                             such as moco_seed1
# SIZE 224 or 448, FAMILY cls, ord, seg or det. 448 is run on seg and det only.

_family_tasks() {
  case $1 in
    cls) echo "cls/*" ;;
    ord) echo "ordinal/*" ;;
    seg) echo "seg/*" ;;
    det) echo "det/*" ;;
    *) return 1 ;;
  esac
}

unit_args() {  # sets ARGS and PRE for a unit name
  local unit=$1 kind size family tasks suffix init a b c d
  IFS=- read -r kind a b c d <<<"$unit"
  PRE=""
  case $kind in
    vitg) size=$a; family=$b ;;
    rc) init=$a; size=$b; family=$c ;;
    *) echo "unknown unit $unit" >&2; return 1 ;;
  esac
  tasks=$(_family_tasks "$family") || { echo "unknown family in $unit" >&2; return 1; }
  suffix=""; [ "$size" = 448 ] && suffix=_448
  local bs=${BS224:-256}; [ "$size" = 448 ] && bs=${BS448:-64}
  if [ "$kind" = vitg ]; then
    ARGS=("encoders/sizes.py:dinov2_g$suffix")
  else
    local s="" m; [ "$init" = scratch ] && s=_scratch
    ARGS=()
    for m in ${d:-dino mae moco}; do ARGS+=("encoders/realcolon.py:$m$s$suffix"); done
  fi
  ARGS+=(--tasks "$tasks" --batch-size "$bs")
  # Detection at 448 runs in its own process with its only protocol, as issue 28 asks.
  [ "$family" = det ] && ARGS+=(--protocols linear_det)
  # GastroVision refuses range requests, so it is downloaded whole before the first task.
  [ "$family" = cls ] && PRE="gastrovision"
  # Mendeley refuses the range requests of streaming EAD2020 (seen 2026-12-05), so it is whole too.
  { [ "$family" = seg ] || [ "$family" = det ]; } && PRE="ead2020"
  return 0
}

_timing() {  # OUTROOT what host start end seconds status
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$2" "$3" "$4" "$5" "$6" "$7" >>"$1/timing.tsv"
}

run_unit() {
  local unit=$1 gpu=$2 root=$3
  local out=$root/$unit status=0
  mkdir -p "$out"
  if [ -f "$out/DONE" ]; then echo "[$unit] already done"; return 0; fi
  unit_args "$unit" || return 2
  [ -f "$out/leaderboard.csv" ] || cp results/leaderboard.csv "$out/leaderboard.csv"
  local start end t0
  start=$(date -Is); t0=$(date +%s)
  echo "[$unit] start $start on $(hostname) gpu $gpu" | tee -a "$out/log.txt"
  {
    # Datasets downloaded whole before the first task; the lock keeps units on one node from
    # downloading the same dataset at once, and a dataset already complete is skipped.
    if [ -n "$PRE" ]; then
      flock -x "${FIND_THOSE_POLYPS_DATA:-data}/.whole.lock" uv run polyps-data fetch --whole $PRE
    fi
    CUDA_VISIBLE_DEVICES=$gpu uv run polyps-evaluate "${ARGS[@]}" \
      --leaderboard "$out/leaderboard.csv" --per-image-dir "$out/per_image" \
      --workers "${UNIT_WORKERS:-8}" --no-feature-cache --resume
  } >>"$out/log.txt" 2>&1 || status=$?
  end=$(date -Is)
  [ "$status" -eq 0 ] && touch "$out/DONE"
  _timing "$root" "eval:$unit" "$(hostname)" "$start" "$end" "$(( $(date +%s) - t0 ))" "$status"
  echo "[$unit] end $end status $status" | tee -a "$out/log.txt"
  return "$status"
}

run_pretrain() {
  local method=$1 init=$2 gpu=$3 outdir=$4 corpus=$5 status=0
  local s="" ; [ "$init" = random ] && s=-scratch
  # PRETRAIN_SEED other than 0 trains a replicate under its own name, e.g. realcolon-vitb14-moco-seed1.
  # PRETRAIN_PREFIX names a run on other corpora (PRETRAIN_CORPORA), e.g. natural-vitb14-moco.
  local seed=${PRETRAIN_SEED:-0} r=""
  [ "$seed" != 0 ] && r=-seed$seed
  local name=${PRETRAIN_PREFIX:-realcolon}-vitb14-$method$s$r
  mkdir -p "$outdir/$name"
  if [ -f "$outdir/$name/$name.safetensors" ]; then echo "[$name] already trained"; return 0; fi
  local start t0; start=$(date -Is); t0=$(date +%s)
  echo "[$name] start $start on $(hostname) gpu $gpu" | tee -a "$outdir/$name/log.txt"
  CUDA_VISIBLE_DEVICES=$gpu uv run polyps-pretrain "$method" --init "$init" --name "$name" \
    --output "$outdir/$name" --root "$corpus" --no-stream --workers "${PRETRAIN_WORKERS:-16}" \
    --seed "$seed" --corpora ${PRETRAIN_CORPORA:-real-colon-train} ${PRETRAIN_ARGS:-} \
    >>"$outdir/$name/log.txt" 2>&1 || status=$?
  _timing "$outdir" "pretrain:$name" "$(hostname)" "$start" "$(date -Is)" "$(( $(date +%s) - t0 ))" "$status"
  echo "[$name] end status $status" | tee -a "$outdir/$name/log.txt"
  return "$status"
}
