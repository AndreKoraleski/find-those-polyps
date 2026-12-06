# Job scripts

These scripts pretrain the ViT-B/14 of issue 8 on REAL-Colon and evaluate the results on every
task of the benchmark. They spread the work over the DGX cluster (H100 and B200), the DGX Spark
nodes of laudite (GB10) and standalone machines. Paths name the hosts of the team: the code in
`/home/user_gustavonovack/find-those-polyps` on the DGX, `/beegfs/home/...` on laudite, and the
scratch and data roots on the local `/tmp` of each node. Adapt them before using the scripts
elsewhere.

## Units of work

`lib/units.sh` defines the unit of work: one encoder set, one task family, one process.

- `vitg-SIZE-FAMILY` evaluates DINOv2 ViT-g/14.
- `rc-INIT-SIZE-FAMILY[-METHOD]` evaluates the pretrained ViT-B/14. INIT is `cont`, continued
  from DINOv2, or `scratch`.

SIZE is 224 or 448, and FAMILY is `cls`, `ord`, `seg` or `det`. METHOD names a factory of
`encoders/realcolon.py`, for instance `dino`, `moco_seed1` or `dino_natural`.

Each unit writes `runs/units/UNIT/` with its own leaderboard, a copy of the published one so
that `--resume` adds only its rows, its per image records, its log and `DONE`. A unit that is
already `DONE` is skipped, so a unit can move between hosts or be resubmitted after a cut.
`runs/units/timing.tsv` records the wall clock time of every unit and pretraining run.

Datasets whose hosts refuse streaming are downloaded whole before the first task, under a lock:
GastroVision for classification, and EAD2020 for segmentation and detection.

## Scripts

| Script | What it does |
|---|---|
| `dgx_pretrain.sbatch` | Pretraining chains, one per GPU (`PLAN`). Each finished run is evaluated on the same GPU while the next one trains. It covers seeds, controls on other corpora and the steps per epoch. Before training it waits for every corpus unit and checks each frame count against `lib/expected_*.txt` |
| `dgx_eval_units.sbatch` | Evaluation units of models already trained, on one GPU with a short limit, so they backfill into a busy queue. It pulls the backbones from dgx-H100-03 when it runs elsewhere |
| `dgx_units.sbatch` | Evaluation units side by side over the GPUs of one job |
| `dgx_fetch.sbatch` | CPU job that caches corpus units on the local disk of dgx-H100-03 |
| `dgx_cache_control.sbatch` | Caches and checks the natural image control corpus, then runs two CPU steps of DINO and MoCo on it |
| `laudite_pretrain.sbatch` | Pretraining on one GB10: a 30 step test at the real batch first, then the run and its evaluation |
| `laudite_units.sbatch` | Evaluation units on one GB10 |
| `../scripts/host_units.sh` | The same units, corpus fetches, cost counts and pretraining on a machine outside Slurm |

The laudite jobs run a memory watchdog, because Slurm there does not enforce `--mem` and CPU and
GPU share the memory of a GB10.

## Lessons from the first runs

- DINO at batch 256 runs out of memory on an 80 GB H100, so it runs at batch 128 with the
  learning rate scaled by the recipe. MoCo v3 and MAE fit at 256.
- `sbatch --export=ALL,PLAN=a,b` splits on the comma. Pass a `PLAN` that holds commas through
  the environment instead.
- A corpus unit must have a single writer per host. The reader discards a unit whose archive
  fails its checksum, which would wipe a copy made by another process.
