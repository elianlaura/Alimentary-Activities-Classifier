#!/bin/bash
#SBATCH --job-name=attn
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
# Una tarea del array = la línea SLURM_ARRAY_TASK_ID (desde 0) de $TASKS, escrita por attn_gen/attn.sh.
# Formato de la línea: "<tf|torch><TAB><comando>". tf usa slurm/env.sh del paquete (entorno deo-tf);
# torch activa el entorno de PyTorch $ENV_TORCH (environment/deo-padts.yml) para los generadores PaD-TS.
# Las etapas que ya escribieron su archivo de fin (done.json, train_done.json, ...) se saltan.
set -eo pipefail
: "${PIPE_DIR:?PIPE_DIR no está definido (usar attn_gen/attn.sh)}"
: "${TASKS:?TASKS no está definido (usar attn_gen/attn.sh)}"
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
[ -n "$line" ] || { echo "no hay tarea $SLURM_ARRAY_TASK_ID en $TASKS" >&2; exit 1; }
tag="${line%%$'\t'*}"; cmd="${line#*$'\t'}"
if [ "$tag" = torch ]; then
  source "${P2_CONFIG:-$PIPE_DIR/config.env}"
  export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
  # shellcheck disable=SC2086
  [ -n "${MODULES:-}" ] && module load $MODULES
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  conda activate "${ENV_TORCH:-deo-padts}"
  PY="$CONDA_PREFIX/bin/python -u"
  echo "[env] env=$CONDA_DEFAULT_ENV python=$CONDA_PREFIX/bin/python host=$(hostname) job=${SLURM_JOB_ID:-local}"
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L || true
else
  source "$PIPE_DIR/slurm/env.sh"
fi
cd "$CODE_DIR"
echo "[attn] $(date '+%F %T') $TASKS #$SLURM_ARRAY_TASK_ID ($tag)"
echo "[attn] $cmd"
start=$(date +%s)
eval "$cmd"
echo "[attn] terminada en $(( $(date +%s) - start )) s"
