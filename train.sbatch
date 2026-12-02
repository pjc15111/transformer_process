#!/bin/bash -l
#SBATCH --job-name=transformer-train
#SBATCH --partition=general_gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load "${PYTHON_MODULE:-python/3.12}"
exec srun .venv-hpc/bin/python -u train.py --device cuda "$@"
