#!/bin/bash -l
#SBATCH --job-name=transformer-setup
#SBATCH --partition=general-gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load "${PYTHON_MODULE:-python/3.12}"
bash setup.sh
srun .venv-hpc/bin/python -c 'import torch; print(torch.cuda.get_device_name(), torch.ones(1, device="cuda").item())'
