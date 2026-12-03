#!/bin/bash -l
#SBATCH --job-name=register-sweep
#SBATCH --partition=general-gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=register-sweep-%j.csv
#SBATCH --error=register-sweep-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load "${PYTHON_MODULE:-python/3.12}"
exec srun .venv-hpc/bin/python -u register_sweep.py --device cuda "$@"
