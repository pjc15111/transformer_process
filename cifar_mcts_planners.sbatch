#!/bin/bash -l
#SBATCH --job-name=cifar-planners
#SBATCH --array=0-95
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=cifar-planners-%A_%a.out
#SBATCH --error=cifar-planners-%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load "${PYTHON_MODULE:-python/3.12}"
export CUDA_VISIBLE_DEVICES=""
workers=${SEARCH_WORKERS:-2}
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / workers))
index=$SLURM_ARRAY_TASK_ID
plans=(fixed fixed frontier)
depths=(3 6 3)
modes=(forecast endpoint)
executions=(first best)
batches=(64 256)
budgets=(12 32)
seeds=(23711 49003)
plan=$((index % 3))
exec srun --cpu-bind=cores "${PYTHON_BIN:-.venv-hpc/bin/python}" -u cifar_mcts.py \
    --planner "${plans[plan]}" --depth "${depths[plan]}" --mode "${modes[index/3%2]}" \
    --execution "${executions[index/6%2]}" --batch "${batches[index/12%2]}" \
    --simulations "${budgets[index/24%2]}" --seed "${seeds[index/48]}" \
    --threads "$SLURM_CPUS_PER_TASK" --workers "$workers" --epochs 1 "$@"
