#!/bin/bash
set -euo pipefail
export PIPE_DIR="${2:?absolute export directory}"
export MPLCONFIGDIR="$PIPE_DIR/a01/.cache/matplotlib"
export TF_NUM_INTRAOP_THREADS=8
export TF_NUM_INTEROP_THREADS=2
export OMP_NUM_THREADS=8
source "$PIPE_DIR/slurm/env.sh"
case "${1:?mode}" in
  analysis) exec "$CONDA_PREFIX/bin/python" -u "$PIPE_DIR/a01/analyze.py" ;;
  smoke) exec "$CONDA_PREFIX/bin/python" -u "$PIPE_DIR/a01/plan.py" --worker 30 --smoke ;;
  full)
    seeds=(30 31 32 33 34)
    exec "$CONDA_PREFIX/bin/python" -u "$PIPE_DIR/a01/plan.py" --worker "${seeds[$SLURM_ARRAY_TASK_ID]}" ;;
  *) exit 2 ;;
esac
