#!/bin/bash -l
#SBATCH --job-name=cifar-coordinate
#SBATCH --array=0-7
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=cifar-coordinate-%A_%a.out
#SBATCH --error=cifar-coordinate-%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load "${PYTHON_MODULE:-python/3.12}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
index=$SLURM_ARRAY_TASK_ID
modes=(endpoint forecast)
execution=(best first)
objective=(gradient policy)
seeds=(23711 49003)
exec srun --cpu-bind=cores "${PYTHON_BIN:-.venv-hpc/bin/python}" -u cifar_mcts.py \
    --named-actions --extra-experts --architecture mlp --history-input rich \
    --coordinate-objective "${objective[index/2%2]}" --mode "${modes[index%2]}" \
    --execution "${execution[index%2]}" --seed "${seeds[index/4]}" --planner frontier \
    --simulations 12 --batch 64 --pilot 16 --epochs 24 --workers 1 --threads "$SLURM_CPUS_PER_TASK" "$@"
