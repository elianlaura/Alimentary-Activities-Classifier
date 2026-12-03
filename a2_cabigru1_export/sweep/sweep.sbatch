#!/bin/bash
#SBATCH --job-name=sweep
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
# Una tarea del array = la línea SLURM_ARRAY_TASK_ID (desde 0) de la lista $TASKS escrita por sweep/sweep.sh.
# Las etapas con done.json se saltan, así que se puede volver a enviar.
set -eo pipefail
: "${PIPE_DIR:?PIPE_DIR no está definido (usar sweep/sweep.sh)}"
: "${TASKS:?TASKS no está definido (usar sweep/sweep.sh)}"
source "$PIPE_DIR/slurm/env.sh"
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
[ -n "$line" ] || { echo "no hay tarea $SLURM_ARRAY_TASK_ID en $TASKS" >&2; exit 1; }
cd "$CODE_DIR"
echo "[sweep] $(date '+%F %T') $TASKS #$SLURM_ARRAY_TASK_ID"
echo "[sweep] $line"
start=$(date +%s)
eval "$line"
echo "[sweep] terminada en $(( $(date +%s) - start )) s"
