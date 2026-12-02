#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if type module >/dev/null 2>&1; then
    module load "${PYTHON_MODULE:-python/3.12}"
    python3.12 -m venv .venv-hpc
    .venv-hpc/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
    .venv-hpc/bin/python -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu124 'torch==2.6.0+cu124'
    .venv-hpc/bin/python -c 'import torch; print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda)'
else
    if [[ -n "${PYTHON_MODULE:-}" || -n "${SLURM_JOB_ID:-}" ]]; then
        echo "Initialize environment modules in the shell before running setup." >&2
        exit 1
    fi
    "${PYTHON:-python3}" -m venv .venv
    .venv/bin/python -m pip install --no-cache-dir torch
    .venv/bin/python -c 'import torch; print("PyTorch", torch.__version__)'
fi
