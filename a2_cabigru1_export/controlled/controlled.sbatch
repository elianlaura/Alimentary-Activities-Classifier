#!/bin/bash
#SBATCH --job-name=ctrl-vol
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
# Executes the zero-based line SLURM_ARRAY_TASK_ID from the tab-separated task file.
set -eo pipefail
: "${PIPE_DIR:?PIPE_DIR is required}"
: "${TASKS:?TASKS is required}"

source "$PIPE_DIR/slurm/env.sh"
export TF_DETERMINISTIC_OPS=1

line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
[ -n "$line" ] || { echo "no task $SLURM_ARRAY_TASK_ID in $TASKS" >&2; exit 1; }
tag="${line%%$'\t'*}"
cmd="${line#*$'\t'}"
cd "$CODE_DIR"
echo "[controlled] $(date '+%F %T') task=$SLURM_ARRAY_TASK_ID tag=$tag file=$TASKS"
echo "[controlled] $cmd"
started=$(date +%s)
eval "$cmd"
echo "[controlled] completed in $(( $(date +%s) - started )) s"
