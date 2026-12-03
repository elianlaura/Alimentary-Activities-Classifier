#!/bin/bash
#SBATCH --job-name=a2-corpus
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# Barrido de corpus de A2 (prompt_a2_corpus.md): solo ajuste fino + evaluación, con los autoencoders
# ya preentrenados sobre diff_gru_{x2,x5,x10,x20,x40}_es. Una tarea del array = un par (corpus, semilla):
# la tarea i usa el corpus i / n_semillas y la semilla i % n_semillas de $CORPORA y $SEEDS.
# Variables que hay que pasar: PIPE_DIR, PRE_DIR (carpeta con diff_gru_<C>_es/seed<S>/autoencoder.keras),
# CORPORA, SEEDS y RUNS (salidas). Igual que a2.sbatch, cada etapa se salta si ya tiene done.json.

set -eo pipefail
: "${PIPE_DIR:?PIPE_DIR no está definido}"
: "${PRE_DIR:?PRE_DIR no está definido}"
: "${CORPORA:?CORPORA no está definido}"
source "$PIPE_DIR/slurm/env.sh"

read -r -a corpora <<< "$CORPORA"
read -r -a seeds <<< "$SEEDS"
n=${#seeds[@]}
C="${corpora[$((SLURM_ARRAY_TASK_ID / n))]}"
SEED="${seeds[$((SLURM_ARRAY_TASK_ID % n))]}"
if [ -z "$C" ] || [ -z "$SEED" ]; then
  echo "no hay corpus/semilla para la tarea $SLURM_ARRAY_TASK_ID" >&2
  exit 1
fi
FT_EPOCHS="${FT_EPOCHS:-200}"

PRE_AE="$PRE_DIR/diff_gru_${C}_es/seed$SEED/autoencoder.keras"
COND="diff_gru_${C}_es_ep200bal_aug_strong"
FT_OUT="$RUNS/finetune/deo_dedup/$COND/seed$SEED"
EV_OUT="$RUNS/inference/$COND/seed$SEED"
cd "$CODE_DIR"
echo "[a2-corpus] $(date '+%F %T') corpus $C semilla $SEED"

step=$(date +%s)
$PY scripts/finetune_aug.py --aug noise,scale,rot --noise-sigma 0.1 --scale-sigma 0.2 --rot-max-deg 30 \
  --data-dir "$DATA_DIR" --pretrained "$PRE_AE" \
  --head deep --activation gelu --n-dense 200 --batch-size 128 --norm none --lr 1e-4 \
  --epochs "$FT_EPOCHS" --early-stop-monitor val_balanced_accuracy --patience 20 \
  --seed "$SEED" --out-dir "$FT_OUT"
echo "[a2-corpus] fine-tuning: $(( $(date +%s) - step )) s"

step=$(date +%s)
$PY scripts/evaluate.py --model "$FT_OUT/best_model.keras" --data-dir "$DATA_DIR" --norm none \
  --reference-ba 0.9055 --out-dir "$EV_OUT"
echo "[a2-corpus] evaluación: $(( $(date +%s) - step )) s"
echo "[a2-corpus] $(date '+%F %T') corpus $C semilla $SEED terminada"
