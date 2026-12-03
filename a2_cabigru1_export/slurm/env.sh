#!/bin/bash
# Lo cargan los dos scripts de Slurm: lee config.env, activa el entorno de conda y
# expone las librerías CUDA que instala tensorflow[and-cuda] con pip.

source "${P2_CONFIG:-$PIPE_DIR/config.env}"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1          # no usar paquetes de ~/.local, que pueden tapar los del entorno
export PYTHONPATH="$CODE_DIR:${PYTHONPATH:-}"
export DEO_REPO="$CODE_DIR"        # finetune_aug.py busca aquí deo/ y scripts/finetune.py
export TF_CPP_MIN_LOG_LEVEL=1
export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_XLA_FLAGS="--tf_xla_auto_jit=0"

if [ -n "${MODULES:-}" ]; then
  # shellcheck disable=SC2086
  module load $MODULES
fi
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$ENV_TF"
# Se llama al python del entorno por su ruta completa: así no importa qué otro python
# haya quedado antes en el PATH heredado de la shell que envió el job.
PY="$CONDA_PREFIX/bin/python -u"

# TensorFlow usa la CPU sin avisar si falta alguna de las librerías CUDA (cublas, cudnn, ...).
libs=$($PY - <<'EOF'
import glob, os, site
for sp in site.getsitepackages():
    found = sorted(p for p in glob.glob(os.path.join(sp, "nvidia", "*", "lib")) if os.path.isdir(p))
    if found:
        print(":".join(found)); break
EOF
)
if [ -n "$libs" ]; then
  export LD_LIBRARY_PATH="$libs:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi
# TF compila kernels en tiempo de ejecución con ptxas. Si no se le indica, usa /usr/local/cuda,
# que en este cluster es CUDA 13.0: sus cubins no los carga el driver 570 (CUDA 12.8) y todo
# falla con CUDA_ERROR_INVALID_IMAGE. Se fuerza el ptxas del entorno (pip, CUDA 12.5).
nvcc_dir=$(dirname "$(echo "$libs" | tr ':' '\n' | grep '/cuda_nvcc/' | head -1)" 2>/dev/null)
if [ -x "$nvcc_dir/bin/ptxas" ]; then
  export XLA_FLAGS="--xla_gpu_cuda_data_dir=$nvcc_dir ${XLA_FLAGS:-}"
  export PATH="$nvcc_dir/bin:$PATH"
fi
echo "[env] env=$CONDA_DEFAULT_ENV python=$CONDA_PREFIX/bin/python host=$(hostname) job=${SLURM_JOB_ID:-local}"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L || true
