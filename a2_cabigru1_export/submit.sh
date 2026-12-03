#!/bin/bash
# Envía el pipeline A2 completo a Slurm:
#   job 1 = array con una tarea por semilla (preentrenamiento -> fine-tuning A2 -> evaluación), con GPU
#   job 2 = análisis de las semillas (sin GPU), empieza cuando termina el array (afterany)
#
#   bash submit.sh              envío normal (semillas de config.env)
#   bash submit.sh --dry-run    muestra los comandos sbatch sin enviarlos
#   bash submit.sh --smoke      prueba rápida: 1 época por etapa, 1 semilla, salidas en runs_smoke/
#   bash submit.sh --after JOBID   espera a que termine otro job antes de empezar
#   bash submit.sh --model cabigru2                    CABiGRU 2 con el corpus de I2-S (nbh_full_x1)
#   bash submit.sh --model cabigru2 --corpus diff_gru_x1   CABiGRU 2 con el corpus de A2
set -euo pipefail
PIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PIPE_DIR

dry=0; smoke=0; after=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) dry=1; shift ;;
    --smoke) smoke=1; shift ;;
    --after) after="$2"; shift 2 ;;
    --model) export A2_MODEL="$2"; shift 2 ;;
    --corpus) export A2_CORPUS="$2"; shift 2 ;;
    *) echo "opción desconocida: $1" >&2; exit 2 ;;
  esac
done

extra_env=""
if [ "$smoke" -eq 1 ]; then
  export RUNS="$PIPE_DIR/runs_smoke"
  extra_env=",RUNS=$RUNS,PRE_EPOCHS=1,FT_EPOCHS=1"
fi
source "${P2_CONFIG:-$PIPE_DIR/config.env}"
[ "$smoke" -eq 1 ] && SEEDS="${SEEDS%% *}"   # solo la primera semilla (tarea 0 del array)

# comprobaciones antes de enviar
for f in "$DATA_DIR/X.npy" "$DATA_DIR/meta.csv" "$DATA_DIR/split.json" \
         "$CODE_DIR/scripts/pretrain.py" "$CODE_DIR/scripts/finetune_aug.py" "$CONDA_SH"; do
  [ -e "$f" ] || { echo "falta $f (revisar config.env)" >&2; exit 2; }
done

common=()
[ -n "$SLURM_ACCOUNT" ] && common+=(--account="$SLURM_ACCOUNT")
[ -n "$SLURM_QOS" ] && common+=(--qos="$SLURM_QOS")
# shellcheck disable=SC2206
[ -n "$SLURM_EXTRA_ARGS" ] && common+=($SLURM_EXTRA_ARGS)

case "$A2_MODEL" in cabigru1|cabigru2) ;; *) echo "--model debe ser cabigru1 o cabigru2" >&2; exit 2 ;; esac
corpus="${A2_CORPUS:-$([ "$A2_MODEL" = cabigru1 ] && echo diff_gru_x1 || echo nbh_full_x1)}"
[ -f "$DATA_ROOT/corpus_$corpus/corpus.npy" ] || { echo "falta $DATA_ROOT/corpus_$corpus/corpus.npy" >&2; exit 2; }
echo "[submit] modelo $A2_MODEL, corpus $corpus"

n=$(wc -w <<< "$SEEDS")
mkdir -p "$RUNS/logs"
seed_cmd=(sbatch --parsable "${common[@]}" --partition="$SLURM_PARTITION_GPU" --gres="$SLURM_GPU_GRES"
  --time="$SLURM_TIME_SEED" --mem="$SLURM_MEM_SEED" --cpus-per-task="$SLURM_CPUS_SEED"
  --array="0-$((n - 1))%$SLURM_MAX_PARALLEL" --output="$RUNS/logs/%x_%A_%a.out"
  --export="ALL,PIPE_DIR=$PIPE_DIR,A2_MODEL=$A2_MODEL,A2_CORPUS=$A2_CORPUS$extra_env")
[ -n "$after" ] && seed_cmd+=(--dependency="afterany:$after")
seed_cmd+=("$PIPE_DIR/slurm/a2.sbatch")

if [ "$dry" -eq 1 ]; then
  echo "[dry-run] ${seed_cmd[*]}"; jid="JOBID"
else
  jid=$("${seed_cmd[@]}"); echo "[submit] semillas ($SEEDS): job $jid"
fi

an_cmd=(sbatch --parsable "${common[@]}" --partition="$SLURM_PARTITION_CPU" --time=01:00:00
  --dependency="afterany:$jid" --output="$RUNS/logs/%x_%j.out"
  --export="ALL,PIPE_DIR=$PIPE_DIR$extra_env" "$PIPE_DIR/slurm/analyze.sbatch")
if [ "$dry" -eq 1 ]; then
  echo "[dry-run] ${an_cmd[*]}"
else
  aid=$("${an_cmd[@]}"); echo "[submit] análisis: job $aid"
  echo "[submit] logs en $RUNS/logs/"
fi
