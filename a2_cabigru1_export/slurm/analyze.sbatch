#!/bin/bash
#SBATCH --job-name=a2-analyze
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# Junta las 5 semillas: media ± desviación estándar e IC 95 % bootstrap por sujetos.
# Escribe runs/analysis/summary.md, bootstrap_ci.md, ... Se envía con submit.sh,
# que lo encadena con afterany al array de semillas.

set -eo pipefail
: "${PIPE_DIR:?PIPE_DIR no está definido (usar submit.sh)}"
source "$PIPE_DIR/slurm/env.sh"
cd "$CODE_DIR"
$PY scripts/analyze.py --runs "$RUNS" --data-root "$DATA_ROOT" --data-name deo_dedup
echo "[a2] resumen en $RUNS/analysis/summary.md"
