#!/bin/bash -l
#SBATCH --job-name=cifar-dual
#SBATCH --array=0-15
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=cifar-dual-%A_%a.out
#SBATCH --error=cifar-dual-%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load "${PYTHON_MODULE:-python/3.12}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
exec srun --cpu-bind=cores "${PYTHON_BIN:-.venv-hpc/bin/python}" -u cifar_dual.py "$SLURM_ARRAY_TASK_ID" --threads "$SLURM_CPUS_PER_TASK" "$@"
