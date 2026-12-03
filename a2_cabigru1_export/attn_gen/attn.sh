#!/bin/bash
# CABiGRU 1 preentrenado con el generador PaD-TS de ATENCIÓN (en lugar del BiGRU): P-attn y A2-attn.
# Esta carpeta (attn_gen/) está dentro del paquete a2_cabigru1_export/ y usa de la carpeta padre:
# config.env, slurm/env.sh, code/ y data/deo_dedup/.
#
# Punto de partida (--start):
#   corpus       (por defecto) usa el corpus x1 ya generado: attn_gen/data/corpus_diff_attn_x1/ (13.096 ventanas)
#                -> 1 preentrenamiento (5 tareas) -> 2 ajuste fino P y A2 (10 tareas)
#   checkpoints  vuelve a muestrear con los generadores ya entrenados (attn_gen/data/generators/*/model_100000.pt)
#                -> muestreo (2) -> corpus (1, sin GPU) -> preentrenamiento -> ajuste fino
#   scratch      entrena los generadores desde cero con attn_gen/data/generator_data/ (100.000 pasos, ~9 h por
#                clase en una L40S) -> muestreo -> corpus -> preentrenamiento -> ajuste fino
# Las etapas se encadenan con afterok. Las de generador usan el entorno de PyTorch (environment/deo-padts.yml,
# nombre en ENV_TORCH, por defecto deo-padts); las demás, el entorno deo-tf de config.env.
#
#   bash attn_gen/attn.sh [--start corpus|checkpoints|scratch] [--dry-run] [--smoke] [--after JOBID]
#   --smoke: semilla 30, 1 época por etapa (y 100 pasos / 2.000 segmentos si hay etapas de generador),
#            salidas en runs_smoke_attn/
# Salidas en $RUNS (por defecto <paquete>/runs_attn/).
set -euo pipefail
AG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPE_DIR="$(dirname "$AG_DIR")"
export PIPE_DIR

start=corpus; dry=0; smoke=0; after=""
while [ $# -gt 0 ]; do
  case "$1" in
    --start) start="$2"; shift 2 ;;
    --dry-run) dry=1; shift ;;
    --smoke) smoke=1; shift ;;
    --after) after="$2"; shift 2 ;;
    *) echo "opción desconocida: $1" >&2; exit 2 ;;
  esac
done
case "$start" in corpus|checkpoints|scratch) ;; *) echo "--start: corpus, checkpoints o scratch" >&2; exit 2 ;; esac

export RUNS="${RUNS:-$PIPE_DIR/runs_attn}"
extra_env=""
if [ "$smoke" -eq 1 ]; then
  RUNS="$PIPE_DIR/runs_smoke_attn"; export RUNS
  extra_env=",PRE_EPOCHS=1,FT_EPOCHS=1,FT_EPOCHS_P=1"
fi
source "${P2_CONFIG:-$PIPE_DIR/config.env}"
ENV_TORCH="${ENV_TORCH:-deo-padts}"
[ "$smoke" -eq 1 ] && SEEDS="${SEEDS%% *}"
GEN_STEPS=100000; NSEG=275037          # como en el cluster original: (R + 1) x 21 segmentos por clase, semilla 1000
[ "$smoke" -eq 1 ] && { GEN_STEPS=100; NSEG=2000; }

case "$start" in
  corpus) CORPUS="$AG_DIR/data/corpus_diff_attn_x1"; need=("$CORPUS/corpus.npy") ;;
  *) CORPUS="$RUNS/corpora/diff_attn_x1"; need=() ;;
esac
need+=("$DATA_DIR/X.npy" "$DATA_DIR/meta.csv" "$DATA_DIR/split.json" "$CODE_DIR/scripts/finetune_aug.py" "$CONDA_SH")
[ "$start" = checkpoints ] && need+=("$AG_DIR/data/generators/attn_drink_w24/model_100000.pt" "$AG_DIR/data/generators/attn_eat_w24/model_100000.pt")
[ "$start" = scratch ] && need+=("$AG_DIR/data/generator_data/drink_w24.npy" "$AG_DIR/data/generator_data/eat_w24.npy")
for f in "${need[@]}"; do [ -e "$f" ] || { echo "falta $f" >&2; exit 2; }; done

TASKS_DIR="$RUNS/attn_tasks"; mkdir -p "$TASKS_DIR" "$RUNS/logs"
for f in g1_gen_train g2_gen_sample g3_corpus 1_pretrain 2_finetune; do : > "$TASKS_DIR/$f.tsv"; done
PADTS="$AG_DIR/code/pad_ts"
for c in drink eat; do
  if [ "$start" = scratch ]; then
    gdir="$RUNS/generators/attn_${c}_w24"
    printf 'torch\t$PY %s/train_deo.py --data %s/data/generator_data/%s_w24.npy --arch attn --out-dir %s --steps %d\n' \
      "$PADTS" "$AG_DIR" "$c" "$gdir" "$GEN_STEPS" >> "$TASKS_DIR/g1_gen_train.tsv"
  else
    gdir="$AG_DIR/data/generators/attn_${c}_w24"
  fi
  printf 'torch\tmkdir -p %s/samples/attn_%s_w24 && $PY %s/sample_deo.py --gen-dir %s --n %d --out %s/samples/attn_%s_w24/samples_shard0.npy --seed 1000\n' \
    "$RUNS" "$c" "$PADTS" "$gdir" "$NSEG" "$RUNS" "$c" >> "$TASKS_DIR/g2_gen_sample.tsv"
done
printf 'tf\tmkdir -p %s/samples && $PY %s/code/build_corpus.py --data-dir %s --kind diffusion --scope minority --multiplier 1 --out-dir %s --generated drink=%s/samples/attn_drink_w24/samples_shard0.npy eat=%s/samples/attn_eat_w24/samples_shard0.npy\n' \
  "$RUNS" "$AG_DIR" "$DATA_DIR" "$CORPUS" "$RUNS" "$RUNS" >> "$TASKS_DIR/g3_corpus.tsv"
HEAD_P='--norm none --lr 1e-4 --early-stop-monitor val_accuracy --head deep --activation gelu --n-dense 200 --epochs ${FT_EPOCHS_P:-50} --batch-size 128'
HEAD_A2='--head deep --activation gelu --n-dense 200 --batch-size 128 --norm none --lr 1e-4 --epochs ${FT_EPOCHS:-200} --early-stop-monitor val_balanced_accuracy --patience 20'
AUG_A2='--aug noise,scale,rot --noise-sigma 0.1 --scale-sigma 0.2 --rot-max-deg 30'
EVAL="--data-dir $DATA_DIR --norm none --reference-ba 0.9055"
for s in $SEEDS; do
  printf 'tf\t$PY scripts/pretrain.py --data-dir %s --corpus %s --norm corpus --output sigmoid --epochs ${PRE_EPOCHS:-1000} --early-stop-patience 20 --val-max-abs-acc 156.96 --batch-size 256 --lr 1e-4 --seed %s --out-dir %s/pretrain/diff_attn_x1_es/seed%s\n' \
    "$DATA_DIR" "$CORPUS" "$s" "$RUNS" "$s" >> "$TASKS_DIR/1_pretrain.tsv"
done
for cond in diff_attn_x1_es diff_attn_x1_es_ep200bal_aug_strong; do
  for s in $SEEDS; do
    ae="$RUNS/pretrain/diff_attn_x1_es/seed$s/autoencoder.keras"; out="$RUNS/finetune/deo_dedup/$cond/seed$s"
    if [ "$cond" = diff_attn_x1_es ]; then
      train="\$PY scripts/finetune.py --data-dir $DATA_DIR --pretrained $ae $HEAD_P --seed $s --out-dir $out"
    else
      train="\$PY scripts/finetune_aug.py $AUG_A2 --data-dir $DATA_DIR --pretrained $ae $HEAD_A2 --seed $s --out-dir $out"
    fi
    printf 'tf\t%s && $PY scripts/evaluate.py --model %s/best_model.keras %s --out-dir %s/inference/%s/seed%s\n' \
      "$train" "$out" "$EVAL" "$RUNS" "$cond" "$s" >> "$TASKS_DIR/2_finetune.tsv"
  done
done

common=()
[ -n "$SLURM_ACCOUNT" ] && common+=(--account="$SLURM_ACCOUNT")
[ -n "$SLURM_QOS" ] && common+=(--qos="$SLURM_QOS")
# shellcheck disable=SC2206
[ -n "$SLURM_EXTRA_ARGS" ] && common+=($SLURM_EXTRA_ARGS)

submit() {  # $1 nombre, $2 lista, $3 gpu|cpu, $4 tiempo, $5 dependencia
  local tasks="$TASKS_DIR/$2" n
  n=$(grep -c . "$tasks")
  if [ "$dry" -eq 0 ]; then local snap="${tasks%.tsv}_$(date +%Y%m%d-%H%M%S).tsv"; cp "$tasks" "$snap"; tasks="$snap"; fi
  local res=(--partition="$SLURM_PARTITION_CPU")
  [ "$3" = gpu ] && res=(--partition="$SLURM_PARTITION_GPU" --gres="$SLURM_GPU_GRES")
  local cmd=(sbatch --parsable "${common[@]}" "${res[@]}" --time="$4" --mem="$SLURM_MEM_SEED"
    --cpus-per-task="$SLURM_CPUS_SEED" --job-name="attn-$1" --array="0-$((n - 1))%$SLURM_MAX_PARALLEL"
    --output="$RUNS/logs/%x_%A_%a.out" --export="ALL,PIPE_DIR=$PIPE_DIR,RUNS=$RUNS,ENV_TORCH=$ENV_TORCH,TASKS=$tasks$extra_env")
  [ -n "$5" ] && cmd+=(--dependency="$5")
  cmd+=("$AG_DIR/attn.sbatch")
  if [ "$dry" -eq 1 ]; then echo "[dry-run] $1 ($n tareas): ${cmd[*]}" >&2; echo "DRY_$1"
  else local jid; jid=$("${cmd[@]}"); echo "[submit] $1 ($n tareas): job $jid" >&2; echo "$jid"; fi
}

dep=""; [ -n "$after" ] && dep="afterany:$after"
if [ "$start" = scratch ]; then jid=$(submit gen_train g1_gen_train.tsv gpu 48:00:00 "$dep"); dep="afterok:$jid"; fi
if [ "$start" != corpus ]; then
  jid=$(submit gen_sample g2_gen_sample.tsv gpu 08:00:00 "$dep"); dep="afterok:$jid"
  jid=$(submit corpus g3_corpus.tsv cpu 04:00:00 "$dep"); dep="afterok:$jid"
fi
jid=$(submit pretrain 1_pretrain.tsv gpu "$SLURM_TIME_SEED" "$dep"); dep="afterok:$jid"
submit finetune 2_finetune.tsv gpu "$SLURM_TIME_SEED" "$dep" > /dev/null
echo "[attn] tareas en $TASKS_DIR, logs en $RUNS/logs/"
