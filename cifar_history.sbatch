#!/bin/bash -l
#SBATCH --job-name=cifar-history
#SBATCH --array=0-105
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=cifar-history-%A_%a.out
#SBATCH --error=cifar-history-%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load "${PYTHON_MODULE:-python/3.12}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
index=$SLURM_ARRAY_TASK_ID
seeds=(23711 49003)
budgets=(12 48)
modes=(endpoint forecast)
moves=(best first)
encoders=(mlp gru transformer)
extra=()
history=rich
# Preserve 0-57. Each new old-input task pairs with task (index - 58).
if ((index >= 58)); then
    history=old
    index=$((index-58))
fi
if ((index < 48)); then
    # recipe x simulations x architecture x experts x seed
    recipe=$((index % 2))
    budget=${budgets[index/2%2]}
    architecture=${encoders[index/4%3]}
    if ((index/12%2)); then extra+=(--extra-experts); fi
    seed=${seeds[index/24]}
elif ((index < 56)); then
    # Matched original ten-input policy controls at both search budgets.
    control=$((index-48))
    recipe=$((control%2))
    budget=${budgets[control/2%2]}
    architecture=original
    seed=${seeds[control/4]}
else
    exec srun --cpu-bind=cores "${PYTHON_BIN:-.venv-hpc/bin/python}" -u cifar_mcts.py \
        --mode adam --seed "${seeds[index-56]}" --batch 64 --threads "$SLURM_CPUS_PER_TASK" --epochs 24 "$@"
fi
exec srun --cpu-bind=cores "${PYTHON_BIN:-.venv-hpc/bin/python}" -u cifar_mcts.py \
    --named-actions --history-input "$history" --architecture "$architecture" "${extra[@]}" --planner frontier \
    --mode "${modes[recipe]}" --execution "${moves[recipe]}" --simulations "$budget" \
    --seed "$seed" --batch 64 --pilot 16 --workers 1 --threads "$SLURM_CPUS_PER_TASK" --epochs 24 "$@"
