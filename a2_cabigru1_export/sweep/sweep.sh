#!/bin/bash
# Barrido del tamaño del corpus sintético para CABiGRU 1 (A2 y P). Esta carpeta (sweep/) está dentro del paquete
# a2_cabigru1_export/ y usa de la carpeta padre: config.env, slurm/env.sh, code/ y data/deo_dedup/.
# Sus propios datos están en sweep/data/.
#
#   Parte 1: A2 con los autoencoders YA preentrenados de x2, x5, x10, x20, x40 (sweep/data/autoencoders/):
#            solo ajuste fino + evaluación, 25 tareas con GPU.
#   Parte 2: corpus más chicos que x1 (sweep/data/corpus_diff_gru_x0p25, x0p5, x0p75, ya construidos):
#            2a preentrenamiento (15 tareas) -> 2b ajuste fino P y A2 (30 tareas, afterok de 2a).
#   Las partes 1 y 2 son independientes.
#
#   bash sweep/sweep.sh [--part 1|2|all] [--dry-run] [--smoke] [--after JOBID]
#   --smoke: 1 época por etapa, una tarea de cada tipo, semilla 30, salidas en runs_smoke_sweep/
# Salidas en $RUNS (por defecto <paquete>/runs_sweep/): pretrain/, finetune/deo_dedup/, inference/, logs/, sweep_tasks/
set -euo pipefail
SWEEP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPE_DIR="$(dirname "$SWEEP_DIR")"
export PIPE_DIR

part=all; dry=0; smoke=0; after=""
while [ $# -gt 0 ]; do
  case "$1" in
    --part) part="$2"; shift 2 ;;
    --dry-run) dry=1; shift ;;
    --smoke) smoke=1; shift ;;
    --after) after="$2"; shift 2 ;;
    *) echo "opción desconocida: $1" >&2; exit 2 ;;
  esac
done
case "$part" in all|1|2) ;; *) echo "--part debe ser 1, 2 o all" >&2; exit 2 ;; esac

export RUNS="${RUNS:-$PIPE_DIR/runs_sweep}"
extra_env=",RUNS=$RUNS"
if [ "$smoke" -eq 1 ]; then
  RUNS="$PIPE_DIR/runs_smoke_sweep"; export RUNS
  extra_env=",RUNS=$RUNS,PRE_EPOCHS=1,FT_EPOCHS=1,FT_EPOCHS_P=1"
fi
source "${P2_CONFIG:-$PIPE_DIR/config.env}"

LARGE="x2 x5 x10 x20 x40"
SMALL="x0p25 x0p5 x0p75"
AE_DIR="$SWEEP_DIR/data/autoencoders"
if [ "$smoke" -eq 1 ]; then SEEDS="${SEEDS%% *}"; LARGE="x2"; SMALL="x0p25"; fi

need=("$DATA_DIR/X.npy" "$DATA_DIR/meta.csv" "$DATA_DIR/split.json" "$CODE_DIR/scripts/finetune_aug.py"
      "$CODE_DIR/scripts/finetune.py" "$CODE_DIR/scripts/pretrain.py" "$CONDA_SH")
for c in $LARGE; do for s in $SEEDS; do need+=("$AE_DIR/diff_gru_${c}_es/seed$s/autoencoder.keras"); done; done
for c in $SMALL; do need+=("$SWEEP_DIR/data/corpus_diff_gru_$c/corpus.npy"); done
for f in "${need[@]}"; do [ -e "$f" ] || { echo "falta $f" >&2; exit 2; }; done

# $PY lo define slurm/env.sh dentro del job; las épocas bajan a 1 con --smoke.
HEAD_P='--norm none --lr 1e-4 --early-stop-monitor val_accuracy --head deep --activation gelu --n-dense 200 --epochs ${FT_EPOCHS_P:-50} --batch-size 128'
HEAD_A2='--head deep --activation gelu --n-dense 200 --batch-size 128 --norm none --lr 1e-4 --epochs ${FT_EPOCHS:-200} --early-stop-monitor val_balanced_accuracy --patience 20'
AUG_A2='--aug noise,scale,rot --noise-sigma 0.1 --scale-sigma 0.2 --rot-max-deg 30'
EVAL="--data-dir $DATA_DIR --norm none --reference-ba 0.9055"
ft_line() {  # $1 P|A2, $2 autoencoder, $3 condición, $4 semilla
  local out="$RUNS/finetune/deo_dedup/$3/seed$4" train
  if [ "$1" = P ]; then
    train="\$PY scripts/finetune.py --data-dir $DATA_DIR --pretrained $2 $HEAD_P --seed $4 --out-dir $out"
  else
    train="\$PY scripts/finetune_aug.py $AUG_A2 --data-dir $DATA_DIR --pretrained $2 $HEAD_A2 --seed $4 --out-dir $out"
  fi
  echo "$train && \$PY scripts/evaluate.py --model $out/best_model.keras $EVAL --out-dir $RUNS/inference/$3/seed$4"
}

TASKS_DIR="$RUNS/sweep_tasks"; mkdir -p "$TASKS_DIR" "$RUNS/logs"
: > "$TASKS_DIR/1_a2_large.tsv"; : > "$TASKS_DIR/2a_pretrain_small.tsv"; : > "$TASKS_DIR/2b_finetune_small.tsv"
for c in $LARGE; do for s in $SEEDS; do
  ft_line A2 "$AE_DIR/diff_gru_${c}_es/seed$s/autoencoder.keras" "diff_gru_${c}_es_ep200bal_aug_strong" "$s" >> "$TASKS_DIR/1_a2_large.tsv"
done; done
for c in $SMALL; do for s in $SEEDS; do
  echo "\$PY scripts/pretrain.py --data-dir $DATA_DIR --corpus $SWEEP_DIR/data/corpus_diff_gru_$c --norm corpus --output sigmoid --epochs \${PRE_EPOCHS:-1000} --early-stop-patience 20 --val-max-abs-acc 156.96 --batch-size 256 --lr 1e-4 --seed $s --out-dir $RUNS/pretrain/diff_gru_${c}_es/seed$s" >> "$TASKS_DIR/2a_pretrain_small.tsv"
done; done
for c in $SMALL; do for s in $SEEDS; do
  ae="$RUNS/pretrain/diff_gru_${c}_es/seed$s/autoencoder.keras"
  ft_line P "$ae" "diff_gru_${c}_es" "$s" >> "$TASKS_DIR/2b_finetune_small.tsv"
  ft_line A2 "$ae" "diff_gru_${c}_es_ep200bal_aug_strong" "$s" >> "$TASKS_DIR/2b_finetune_small.tsv"
done; done

common=()
[ -n "$SLURM_ACCOUNT" ] && common+=(--account="$SLURM_ACCOUNT")
[ -n "$SLURM_QOS" ] && common+=(--qos="$SLURM_QOS")
# shellcheck disable=SC2206
[ -n "$SLURM_EXTRA_ARGS" ] && common+=($SLURM_EXTRA_ARGS)

submit() {  # $1 nombre, $2 lista, $3 dependencia
  local tasks="$TASKS_DIR/$2" n
  n=$(grep -c . "$tasks")
  if [ "$dry" -eq 0 ]; then local snap="${tasks%.tsv}_$(date +%Y%m%d-%H%M%S).tsv"; cp "$tasks" "$snap"; tasks="$snap"; fi
  local cmd=(sbatch --parsable "${common[@]}" --partition="$SLURM_PARTITION_GPU" --gres="$SLURM_GPU_GRES"
    --time="$SLURM_TIME_SEED" --mem="$SLURM_MEM_SEED" --cpus-per-task="$SLURM_CPUS_SEED" --job-name="sweep-$1"
    --array="0-$((n - 1))%$SLURM_MAX_PARALLEL" --output="$RUNS/logs/%x_%A_%a.out"
    --export="ALL,PIPE_DIR=$PIPE_DIR,TASKS=$tasks$extra_env")
  [ -n "$3" ] && cmd+=(--dependency="$3")
  cmd+=("$SWEEP_DIR/sweep.sbatch")
  if [ "$dry" -eq 1 ]; then echo "[dry-run] $1 ($n tareas): ${cmd[*]}" >&2; echo "DRY_$1"
  else local jid; jid=$("${cmd[@]}"); echo "[submit] $1 ($n tareas): job $jid" >&2; echo "$jid"; fi
}

first=""; [ -n "$after" ] && first="afterany:$after"
if [ "$part" != 2 ]; then submit a2_large 1_a2_large.tsv "$first" > /dev/null; fi
if [ "$part" != 1 ]; then
  jid=$(submit pretrain_small 2a_pretrain_small.tsv "$first")
  submit finetune_small 2b_finetune_small.tsv "afterok:$jid" > /dev/null
fi
echo "[sweep] tareas en $TASKS_DIR, logs en $RUNS/logs/"
