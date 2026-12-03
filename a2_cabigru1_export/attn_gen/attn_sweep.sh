#!/bin/bash
# Barrido del tamaño del corpus sintético con el generador PaD-TS de ATENCIÓN, solo receta A2 (DPT-AFT).
# Es el equivalente de sweep/sweep.sh (generador BiGRU) para el generador de atención: corpus
# x0.25, x0.5, x0.75, x2, x5, x10, x20, x40 (x1 ya está en runs_attn/). Usa attn.sbatch, config.env,
# slurm/env.sh, code/ y data/deo_dedup/ del paquete.
#
# Los generadores ya entrenados (attn_gen/data/generators/attn_{drink,eat}_w24/) se muestrean en fragmentos de
# NSEG segmentos (semilla 1000 + i; el fragmento 0 repite la receta del x1 original). Cada corpus usa los
# primeros fragmentos que necesita, así que los corpus chicos son prefijos de los grandes:
#   nivel 1: x0p25 x0p5 x0p75 x2 -> fragmento 0      nivel 4: x20 -> fragmentos 0-9
#   nivel 2: x5                  -> fragmentos 0-2   nivel 5: x40 -> fragmentos 0-19
#   nivel 3: x10                 -> fragmentos 0-4
# Etapas: muestreo (un array, en orden de fragmento) -> corpus del nivel (afterok de sus fragmentos)
#         -> preentrenamiento (afterok) -> ajuste fino A2 + evaluación (aftercorr: cada semilla al terminar la suya).
#
#   bash attn_gen/attn_sweep.sh [--dry-run] [--smoke] [--after JOBID]
#   --smoke: semilla 30, solo x0p25, 2.000 segmentos y 1 época por etapa, salidas en runs_smoke_attn_sweep/
# Salidas en $RUNS (por defecto <paquete>/runs_attn_sweep/).
set -euo pipefail
AG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPE_DIR="$(dirname "$AG_DIR")"
export PIPE_DIR

dry=0; smoke=0; after=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) dry=1; shift ;;
    --smoke) smoke=1; shift ;;
    --after) after="$2"; shift 2 ;;
    *) echo "opción desconocida: $1" >&2; exit 2 ;;
  esac
done

export RUNS="${RUNS:-$PIPE_DIR/runs_attn_sweep}"
extra_env=""
if [ "$smoke" -eq 1 ]; then
  RUNS="$PIPE_DIR/runs_smoke_attn_sweep"; export RUNS
  extra_env=",PRE_EPOCHS=1,FT_EPOCHS=1"
fi
source "${P2_CONFIG:-$PIPE_DIR/config.env}"
ENV_TORCH="${ENV_TORCH:-padts}"   # mismas versiones que environment/deo-padts.yml
NSEG=275037                       # segmentos por fragmento: (R + 1) x 21, como el muestreo x1 original
# nivel -> "corpus:multiplicador ..." y número de fragmentos por clase que necesita
TIERS=(1 2 3 4 5)
declare -A T_CORP=([1]="x0p25:0.25 x0p5:0.5 x0p75:0.75 x2:2" [2]="x5:5" [3]="x10:10" [4]="x20:20" [5]="x40:40")
declare -A T_SHARDS=([1]=1 [2]=3 [3]=5 [4]=10 [5]=20)
declare -A T_TIME=([1]=24:00:00 [2]=24:00:00 [3]=24:00:00 [4]=48:00:00 [5]=48:00:00)  # preentrenamiento
if [ "$smoke" -eq 1 ]; then
  SEEDS="${SEEDS%% *}"; NSEG=2000; TIERS=(1); T_CORP[1]="x0p25:0.0005"
fi
N_SHARDS=${T_SHARDS[${TIERS[-1]}]}

GEN="$AG_DIR/data/generators"
need=("$DATA_DIR/X.npy" "$DATA_DIR/meta.csv" "$DATA_DIR/split.json" "$CODE_DIR/scripts/finetune_aug.py"
      "$CODE_DIR/scripts/pretrain.py" "$CONDA_SH" "$GEN/attn_drink_w24/model_100000.pt" "$GEN/attn_eat_w24/model_100000.pt")
for f in "${need[@]}"; do [ -e "$f" ] || { echo "falta $f" >&2; exit 2; }; done

TASKS_DIR="$RUNS/attn_tasks"; mkdir -p "$TASKS_DIR" "$RUNS/logs"
PADTS="$AG_DIR/code/pad_ts"
shard() { echo "$RUNS/samples/attn_$1_w24/samples_shard$2.npy"; }  # $1 clase, $2 índice
: > "$TASKS_DIR/s1_gen_sample.tsv"
for ((i = 0; i < N_SHARDS; i++)); do
  for c in drink eat; do  # tarea 2i = drink, 2i+1 = eat
    printf 'torch\tmkdir -p %s/samples/attn_%s_w24 && $PY %s/sample_deo.py --gen-dir %s/attn_%s_w24 --n %d --out %s --seed %d\n' \
      "$RUNS" "$c" "$PADTS" "$GEN" "$c" "$NSEG" "$(shard "$c" "$i")" $((1000 + i)) >> "$TASKS_DIR/s1_gen_sample.tsv"
  done
done

HEAD_A2='--head deep --activation gelu --n-dense 200 --batch-size 128 --norm none --lr 1e-4 --epochs ${FT_EPOCHS:-200} --early-stop-monitor val_balanced_accuracy --patience 20'
AUG_A2='--aug noise,scale,rot --noise-sigma 0.1 --scale-sigma 0.2 --rot-max-deg 30'
EVAL="--data-dir $DATA_DIR --norm none --reference-ba 0.9055"
for t in "${TIERS[@]}"; do
  : > "$TASKS_DIR/t${t}_corpus.tsv"; : > "$TASKS_DIR/t${t}_pretrain.tsv"; : > "$TASKS_DIR/t${t}_finetune.tsv"
  gen_d=""; gen_e=""
  for ((i = 0; i < T_SHARDS[$t]; i++)); do gen_d+="${gen_d:+,}$(shard drink "$i")"; gen_e+="${gen_e:+,}$(shard eat "$i")"; done
  for cm in ${T_CORP[$t]}; do
    name="${cm%%:*}"; mult="${cm#*:}"; corpus="$RUNS/corpora/diff_attn_$name"
    printf 'tf\t$PY %s/code/build_corpus.py --data-dir %s --kind diffusion --scope minority --multiplier %s --out-dir %s --generated drink=%s eat=%s\n' \
      "$AG_DIR" "$DATA_DIR" "$mult" "$corpus" "$gen_d" "$gen_e" >> "$TASKS_DIR/t${t}_corpus.tsv"
    for s in $SEEDS; do
      pre="$RUNS/pretrain/diff_attn_${name}_es/seed$s"; cond="diff_attn_${name}_es_ep200bal_aug_strong"
      out="$RUNS/finetune/deo_dedup/$cond/seed$s"
      printf 'tf\t$PY scripts/pretrain.py --data-dir %s --corpus %s --norm corpus --output sigmoid --epochs ${PRE_EPOCHS:-1000} --early-stop-patience 20 --val-max-abs-acc 156.96 --batch-size 256 --lr 1e-4 --seed %s --out-dir %s\n' \
        "$DATA_DIR" "$corpus" "$s" "$pre" >> "$TASKS_DIR/t${t}_pretrain.tsv"
      # misma línea i en t*_pretrain.tsv y t*_finetune.tsv: aftercorr empareja las tareas por índice
      printf 'tf\t$PY scripts/finetune_aug.py %s --data-dir %s --pretrained %s/autoencoder.keras %s --seed %s --out-dir %s && $PY scripts/evaluate.py --model %s/best_model.keras %s --out-dir %s/inference/%s/seed%s\n' \
        "$AUG_A2" "$DATA_DIR" "$pre" "$HEAD_A2" "$s" "$out" "$out" "$EVAL" "$RUNS" "$cond" "$s" >> "$TASKS_DIR/t${t}_finetune.tsv"
    done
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
    --cpus-per-task="$SLURM_CPUS_SEED" --job-name="attnsw-$1" --array="0-$((n - 1))%$SLURM_MAX_PARALLEL"
    --output="$RUNS/logs/%x_%A_%a.out" --export="ALL,PIPE_DIR=$PIPE_DIR,RUNS=$RUNS,ENV_TORCH=$ENV_TORCH,TASKS=$tasks$extra_env")
  [ -n "$5" ] && cmd+=(--dependency="$5")
  cmd+=("$AG_DIR/attn.sbatch")
  if [ "$dry" -eq 1 ]; then echo "[dry-run] $1 ($n tareas): ${cmd[*]}" >&2; echo "DRY_$1"
  else local jid; jid=$("${cmd[@]}"); echo "[submit] $1 ($n tareas): job $jid" >&2; echo "$jid"; fi
}

dep=""; [ -n "$after" ] && dep="afterany:$after"
sample=$(submit sample s1_gen_sample.tsv gpu 06:00:00 "$dep")
for t in "${TIERS[@]}"; do
  d="afterok"; for ((k = 0; k < 2 * T_SHARDS[$t]; k++)); do d+=":${sample}_$k"; done
  jid=$(submit "t${t}_corpus" "t${t}_corpus.tsv" cpu 04:00:00 "$d")
  jid=$(submit "t${t}_pretrain" "t${t}_pretrain.tsv" gpu "${T_TIME[$t]}" "afterok:$jid")
  submit "t${t}_finetune" "t${t}_finetune.tsv" gpu "$SLURM_TIME_SEED" "aftercorr:$jid" > /dev/null
done
echo "[attn_sweep] tareas en $TASKS_DIR, logs en $RUNS/logs/"
