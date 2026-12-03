#!/bin/bash
# Submit the complete fixed-budget attention-PaD-TS volume experiment.
#
# Initialization: one canonical CPU checkpoint for every seed.
# Phase A: x0.25/x1/x40, seed 30, followed by a fail-fast verification gate.
# Phase B: all 9 volumes x 5 seeds, followed by a complete budget/provenance gate.
# Phase C: DPT and DPT-AFT fine-tuning (90 runs), then statistical analysis.
#
# Existing original outputs are read-only. Controlled outputs default to
# <package>/runs_attn_fixed23500. Re-running this command safely skips completed
# stages; interrupted pretraining resumes from its latest saved checkpoint.
#
#   bash controlled/run_controlled.sh [--dry-run] [--after JOBID]
set -euo pipefail
CONTROLLED_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPE_DIR="$(dirname "$CONTROLLED_DIR")"
export PIPE_DIR

dry=0
after=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) dry=1; shift ;;
    --after) after="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

export RUNS="${RUNS:-$PIPE_DIR/runs_attn_fixed23500}"
source "${P2_CONFIG:-$PIPE_DIR/config.env}"
NORM_STATS="$CONTROLLED_DIR/x1_norm_stats.json"
VOLUMES=(x0p25 x0p5 x0p75 x1 x2 x5 x10 x20 x40)
SEED_LIST=(30 31 32 33 34)
declare -A CORPUS
CORPUS[x0p25]="$PIPE_DIR/runs_attn_sweep/corpora/diff_attn_x0p25"
CORPUS[x0p5]="$PIPE_DIR/runs_attn_sweep/corpora/diff_attn_x0p5"
CORPUS[x0p75]="$PIPE_DIR/runs_attn_sweep/corpora/diff_attn_x0p75"
CORPUS[x1]="$PIPE_DIR/attn_gen/data/corpus_diff_attn_x1"
CORPUS[x2]="$PIPE_DIR/runs_attn_sweep/corpora/diff_attn_x2"
CORPUS[x5]="$PIPE_DIR/runs_attn_sweep/corpora/diff_attn_x5"
CORPUS[x10]="$PIPE_DIR/runs_attn_sweep/corpora/diff_attn_x10"
CORPUS[x20]="$PIPE_DIR/runs_attn_sweep/corpora/diff_attn_x20"
CORPUS[x40]="$PIPE_DIR/runs_attn_sweep/corpora/diff_attn_x40"

required=(
  "$DATA_DIR/X.npy" "$DATA_DIR/meta.csv" "$DATA_DIR/split.json" "$NORM_STATS"
  "$CODE_DIR/scripts/pretrain_fixed_steps.py" "$CODE_DIR/scripts/finetune.py"
  "$CODE_DIR/scripts/finetune_aug.py" "$CONTROLLED_DIR/verify_phase_a.py"
  "$CONTROLLED_DIR/analyze_controlled.py" "$CONTROLLED_DIR/create_initial_weights.py" "$CONDA_SH"
)
for volume in "${VOLUMES[@]}"; do
  required+=("${CORPUS[$volume]}/corpus.npy" "${CORPUS[$volume]}/labels.npy" "${CORPUS[$volume]}/manifest.json")
done
for path in "${required[@]}"; do
  [ -e "$path" ] || { echo "missing required input: $path" >&2; exit 2; }
done

TASKS_DIR="$RUNS/tasks"
mkdir -p "$TASKS_DIR" "$RUNS/logs"
INITIALIZE="$TASKS_DIR/initialize.tsv"
PHASE_A="$TASKS_DIR/phase_a_pretrain.tsv"
PHASE_A_VERIFY="$TASKS_DIR/phase_a_verify.tsv"
FULL_PRETRAIN="$TASKS_DIR/full_pretrain.tsv"
FULL_VERIFY="$TASKS_DIR/full_verify.tsv"
FINETUNE="$TASKS_DIR/finetune.tsv"
ANALYZE="$TASKS_DIR/analyze.tsv"
: > "$INITIALIZE"
: > "$PHASE_A"
: > "$PHASE_A_VERIFY"
: > "$FULL_PRETRAIN"
: > "$FULL_VERIFY"
: > "$FINETUNE"
: > "$ANALYZE"

pretrain_task() {
  local volume="$1" seed="$2" task_file="$3"
  local out="$RUNS/pretrain/diff_attn_${volume}_fixed23500/seed${seed}"
  local initial="$RUNS/initialization/seed${seed}/autoencoder.weights.h5"
  printf 'tf\t$PY scripts/pretrain_fixed_steps.py --data-dir %s --corpus %s --norm-stats %s --initial-weights %s --out-dir %s --seed %s --updates 23500 --batch-size 256 --lr 1e-4 --output sigmoid --val-interval 500 --checkpoint-interval 2500 --val-max-abs-acc 156.96 --deterministic\n' \
    "$DATA_DIR" "${CORPUS[$volume]}" "$NORM_STATS" "$initial" "$out" "$seed" >> "$task_file"
}

for seed in "${SEED_LIST[@]}"; do
  printf 'tf\t$PY %s/create_initial_weights.py --seed %s --output sigmoid --out-dir %s/initialization/seed%s\n' \
    "$CONTROLLED_DIR" "$seed" "$RUNS" "$seed" >> "$INITIALIZE"
done

for volume in x0p25 x1 x40; do
  pretrain_task "$volume" 30 "$PHASE_A"
done
printf 'tf\t$PY %s/verify_phase_a.py --runs %s --seeds 30 --volumes x0p25 x1 x40 --updates 23500 --batch-size 256 --name phase_a\n' \
  "$CONTROLLED_DIR" "$RUNS" >> "$PHASE_A_VERIFY"

for volume in "${VOLUMES[@]}"; do
  for seed in "${SEED_LIST[@]}"; do
    pretrain_task "$volume" "$seed" "$FULL_PRETRAIN"
  done
done
printf 'tf\t$PY %s/verify_phase_a.py --runs %s --seeds 30 31 32 33 34 --volumes x0p25 x0p5 x0p75 x1 x2 x5 x10 x20 x40 --updates 23500 --batch-size 256 --name full_pretraining\n' \
  "$CONTROLLED_DIR" "$RUNS" >> "$FULL_VERIFY"

HEAD_DPT='--head deep --activation gelu --n-dense 200 --batch-size 128 --norm none --lr 1e-4 --epochs 50 --early-stop-monitor val_accuracy --patience 20 --deterministic'
HEAD_AFT='--head deep --activation gelu --n-dense 200 --batch-size 128 --norm none --lr 1e-4 --epochs 200 --early-stop-monitor val_balanced_accuracy --patience 20 --deterministic'
AUG_AFT='--aug noise,scale,rot --noise-sigma 0.1 --scale-sigma 0.2 --rot-max-deg 30'
for volume in "${VOLUMES[@]}"; do
  for seed in "${SEED_LIST[@]}"; do
    ae="$RUNS/pretrain/diff_attn_${volume}_fixed23500/seed${seed}/autoencoder.keras"
    condition="diff_attn_${volume}_fixed23500"
    out="$RUNS/finetune/deo_dedup/$condition/seed${seed}"
    inference="$RUNS/inference/$condition/seed${seed}"
    printf 'tf\t$PY scripts/finetune.py --data-dir %s --pretrained %s %s --seed %s --out-dir %s && $PY scripts/evaluate.py --model %s/best_model.keras --data-dir %s --norm none --n-boot 10000 --out-dir %s\n' \
      "$DATA_DIR" "$ae" "$HEAD_DPT" "$seed" "$out" "$out" "$DATA_DIR" "$inference" >> "$FINETUNE"

    condition="diff_attn_${volume}_fixed23500_ep200bal_aug_strong"
    out="$RUNS/finetune/deo_dedup/$condition/seed${seed}"
    inference="$RUNS/inference/$condition/seed${seed}"
    printf 'tf\t$PY scripts/finetune_aug.py %s --data-dir %s --pretrained %s %s --seed %s --out-dir %s && $PY scripts/evaluate.py --model %s/best_model.keras --data-dir %s --norm none --n-boot 10000 --out-dir %s\n' \
      "$AUG_AFT" "$DATA_DIR" "$ae" "$HEAD_AFT" "$seed" "$out" "$out" "$DATA_DIR" "$inference" >> "$FINETUNE"
  done
done

printf 'tf\t$PY %s/analyze_controlled.py --controlled-runs %s --original-attn-runs %s/runs_attn --original-sweep-runs %s/runs_attn_sweep --out-dir %s/analysis --n-boot 10000\n' \
  "$CONTROLLED_DIR" "$RUNS" "$PIPE_DIR" "$PIPE_DIR" "$RUNS" >> "$ANALYZE"

common=()
[ -n "$SLURM_ACCOUNT" ] && common+=(--account="$SLURM_ACCOUNT")
[ -n "$SLURM_QOS" ] && common+=(--qos="$SLURM_QOS")
# shellcheck disable=SC2206
[ -n "$SLURM_EXTRA_ARGS" ] && common+=($SLURM_EXTRA_ARGS)

submit() {
  local name="$1" tasks="$2" resource="$3" time_limit="$4" dependency="$5"
  local count snapshot
  count=$(grep -c . "$tasks")
  if [ "$dry" -eq 0 ]; then
    snapshot="${tasks%.tsv}_$(date +%Y%m%d-%H%M%S).tsv"
    cp "$tasks" "$snapshot"
    tasks="$snapshot"
  fi
  local resources=(--partition="$SLURM_PARTITION_CPU")
  [ "$resource" = gpu ] && resources=(--partition="$SLURM_PARTITION_GPU" --gres="$SLURM_GPU_GRES")
  local cmd=(sbatch --parsable "${common[@]}" "${resources[@]}" --time="$time_limit"
    --mem="$SLURM_MEM_SEED" --cpus-per-task="$SLURM_CPUS_SEED" --job-name="ctrl-$name"
    --array="0-$((count - 1))%$SLURM_MAX_PARALLEL" --output="$RUNS/logs/%x_%A_%a.out"
    --export="ALL,PIPE_DIR=$PIPE_DIR,RUNS=$RUNS,TASKS=$tasks")
  [ -n "$dependency" ] && cmd+=(--dependency="$dependency")
  cmd+=("$CONTROLLED_DIR/controlled.sbatch")
  if [ "$dry" -eq 1 ]; then
    echo "[dry-run] $name ($count tasks): ${cmd[*]}" >&2
    echo "DRY_$name"
  else
    local job_id
    job_id=$("${cmd[@]}")
    echo "[submit] $name ($count tasks): job $job_id" >&2
    echo "$job_id"
  fi
}

dependency=""
[ -n "$after" ] && dependency="afterany:$after"
job_initialize=$(submit initialize "$INITIALIZE" cpu 00:30:00 "$dependency")
job_phase_a=$(submit phase-a "$PHASE_A" gpu "$SLURM_TIME_SEED" "afterok:$job_initialize")
job_phase_a_verify=$(submit phase-a-verify "$PHASE_A_VERIFY" cpu 00:30:00 "afterok:$job_phase_a")
job_pretrain=$(submit pretrain "$FULL_PRETRAIN" gpu "$SLURM_TIME_SEED" "afterok:$job_phase_a_verify")
job_pretrain_verify=$(submit pretrain-verify "$FULL_VERIFY" cpu 00:30:00 "afterok:$job_pretrain")
job_finetune=$(submit finetune "$FINETUNE" gpu "$SLURM_TIME_SEED" "afterok:$job_pretrain_verify")
job_analysis=$(submit analysis "$ANALYZE" cpu 04:00:00 "afterok:$job_finetune")

echo "[controlled] RUNS=$RUNS"
echo "[controlled] jobs: initialize=$job_initialize phase_a=$job_phase_a phase_a_verify=$job_phase_a_verify pretrain=$job_pretrain pretrain_verify=$job_pretrain_verify finetune=$job_finetune analysis=$job_analysis"
