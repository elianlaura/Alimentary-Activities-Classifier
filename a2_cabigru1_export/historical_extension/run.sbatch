#!/bin/bash
set -euo pipefail
export PIPE_DIR="${1:?export path}"
export MPLCONFIGDIR="$PIPE_DIR/runs_historical_extension/cache"
source "$PIPE_DIR/slurm/env.sh"
exec "$CONDA_PREFIX/bin/python" -u "$PIPE_DIR/historical_extension/launch.py" worker "$2" "$SLURM_ARRAY_TASK_ID" "$3"
