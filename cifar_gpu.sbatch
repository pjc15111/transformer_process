#!/bin/bash -l
#SBATCH --job-name=cifar-sweep
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=cifar-sweep-%j.out
#SBATCH --error=cifar-sweep-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load "${PYTHON_MODULE:-python/3.12}"
exec srun "${PYTHON_BIN:-.venv-hpc/bin/python}" -u cifar_gpu_sweep.py "$@"
