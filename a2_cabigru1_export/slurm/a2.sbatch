#!/bin/bash
#SBATCH --job-name=a2-seed
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
# Una tarea del array = una semilla: preentrenamiento -> fine-tuning A2 -> evaluación.
# El modelo (A2_MODEL: cabigru1 o cabigru2) y el corpus sintético (A2_CORPUS) se eligen en
# config.env o con las opciones --model y --corpus de submit.sh.
# La tarea i usa la semilla número i de $SEEDS (config.env). Se envía con submit.sh,
# que pasa la partición, la GPU, el tiempo y PIPE_DIR.
#
# Cada etapa escribe done.json al terminar. Si el job se corta, volver a enviarlo:
# las etapas que ya tienen done.json se saltan.

set -eo pipefail
: "${PIPE_DIR:?PIPE_DIR no está definido (usar submit.sh)}"
source "$PIPE_DIR/slurm/env.sh"

read -r -a seeds <<< "$SEEDS"
SEED="${seeds[$SLURM_ARRAY_TASK_ID]}"
if [ -z "$SEED" ]; then
  echo "no hay semilla para la tarea $SLURM_ARRAY_TASK_ID (SEEDS='$SEEDS')" >&2
  exit 1
fi

# Solo para pruebas rápidas: submit.sh --smoke pone 1 época en cada etapa.
PRE_EPOCHS="${PRE_EPOCHS:-1000}"
FT_EPOCHS="${FT_EPOCHS:-200}"

# Modelo: CABiGRU 1 = codificador original con su decoder. CABiGRU 2 = front-end F1 (Conv1D kernel 5,
# 64 y 128 filtros, BatchNorm, GELU) + regularización F5 (un solo Dropout 0,2, sin L2), con el
# decoder renovado (Conv1D kernel 5 + BatchNorm).
case "$A2_MODEL" in
  cabigru1) PRETRAIN=(scripts/pretrain.py); TAG="" ;;
  cabigru2) PRETRAIN=(scripts/pretrain_variant.py --variant F1_F5 --decoder conv5bn); TAG="_F1_F5_dec5bn" ;;
  *) echo "A2_MODEL desconocido: '$A2_MODEL' (cabigru1 o cabigru2)" >&2; exit 2 ;;
esac
# Corpus por defecto: el que usó el experimento original de cada modelo
# (A2 = cabigru1 con diff_gru_x1; I2-S = cabigru2 con nbh_full_x1).
if [ -z "$A2_CORPUS" ]; then
  if [ "$A2_MODEL" = cabigru1 ]; then A2_CORPUS=diff_gru_x1; else A2_CORPUS=nbh_full_x1; fi
fi
CORPUS_DIR="$DATA_ROOT/corpus_$A2_CORPUS"
[ -f "$CORPUS_DIR/corpus.npy" ] || { echo "no existe $CORPUS_DIR/corpus.npy" >&2; exit 2; }
# Nombres de las carpetas: los mismos que en el cluster original.
case "$A2_CORPUS" in diff_gru_*) PRE_CONDITION="${A2_CORPUS}_es$TAG" ;; *) PRE_CONDITION="diff_gru_${A2_CORPUS}_es$TAG" ;; esac
CONDITION="${PRE_CONDITION}_ep200bal_aug_strong"

PRE_OUT="$RUNS/pretrain/$PRE_CONDITION/seed$SEED"
FT_OUT="$RUNS/finetune/deo_dedup/$CONDITION/seed$SEED"
EV_OUT="$RUNS/inference/$CONDITION/seed$SEED"
cd "$CODE_DIR"
echo "[a2] $(date '+%F %T') semilla $SEED, modelo $A2_MODEL, corpus $A2_CORPUS -> $CONDITION"

# 1) Preentrenamiento del autoencoder (variante B, igual que diff_gru_x1_es y que I2):
#    corpus sintético de difusión x1 (13.096 ventanas), normalización con las estadísticas del
#    corpus, salida sigmoide, hasta 1.000 épocas con parada temprana (paciencia 20) sobre el MSE
#    de reconstrucción de ventanas reales de validación.
step=$(date +%s)
$PY "${PRETRAIN[@]}" --data-dir "$DATA_DIR" --corpus "$CORPUS_DIR" --norm corpus --output sigmoid \
  --epochs "$PRE_EPOCHS" --early-stop-patience 20 --val-max-abs-acc 156.96 \
  --batch-size 256 --lr 1e-4 --seed "$SEED" --out-dir "$PRE_OUT"
echo "[a2] preentrenamiento: $(( $(date +%s) - step )) s"

# 2) Fine-tuning A2 sobre las ventanas reales: entradas sin normalizar, lr 1e-4, cabeza "deep"
#    con GELU y 200 neuronas, hasta 200 épocas, parada por val_balanced_accuracy (paciencia 20).
#    Aumentación fuerte solo en train: ruido 0,10, escalado 0,2, rotación hasta 30 grados,
#    cada transformación con probabilidad 0,5 por ventana.
step=$(date +%s)
$PY scripts/finetune_aug.py --aug noise,scale,rot --noise-sigma 0.1 --scale-sigma 0.2 --rot-max-deg 30 \
  --data-dir "$DATA_DIR" --pretrained "$PRE_OUT/autoencoder.keras" \
  --head deep --activation gelu --n-dense 200 --batch-size 128 --norm none --lr 1e-4 \
  --epochs "$FT_EPOCHS" --early-stop-monitor val_balanced_accuracy --patience 20 \
  --seed "$SEED" --out-dir "$FT_OUT"
echo "[a2] fine-tuning: $(( $(date +%s) - step )) s"

# 3) Evaluación del mejor modelo en validación y test.
step=$(date +%s)
$PY scripts/evaluate.py --model "$FT_OUT/best_model.keras" --data-dir "$DATA_DIR" --norm none \
  --reference-ba 0.9055 --out-dir "$EV_OUT"
echo "[a2] evaluación: $(( $(date +%s) - step )) s"
echo "[a2] $(date '+%F %T') semilla $SEED terminada"
