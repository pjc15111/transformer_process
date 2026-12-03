#!/bin/bash -l
#SBATCH --job-name=cifar-mcts
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=cifar-mcts-%A_%a.out
#SBATCH --error=cifar-mcts-%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load "${PYTHON_MODULE:-python/3.12}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
modes=(endpoint path)
exec srun --cpu-bind=cores "${PYTHON_BIN:-.venv-hpc/bin/python}" -u cifar_mcts.py \
    --mode "${modes[$SLURM_ARRAY_TASK_ID]}" --threads "$SLURM_CPUS_PER_TASK" \
    --seconds 300 --steps 100000 "$@"
