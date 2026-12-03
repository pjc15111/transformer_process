#!/bin/bash -l
#SBATCH --job-name=cifar-mcts
#SBATCH --array=0-8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=cifar-mcts-%A_%a.out
#SBATCH --error=cifar-mcts-%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load "${PYTHON_MODULE:-python/3.12}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
modes=(endpoint path forecast endpoint forecast endpoint forecast endpoint forecast)
seeds=(23711 23711 23711 49003 49003 23711 23711 49003 49003)
execution=(first first first first first leaf leaf leaf leaf)
exec srun --cpu-bind=cores "${PYTHON_BIN:-.venv-hpc/bin/python}" -u cifar_mcts.py \
    --mode "${modes[$SLURM_ARRAY_TASK_ID]}" --threads "$SLURM_CPUS_PER_TASK" \
    --execution "${execution[$SLURM_ARRAY_TASK_ID]}" --seed "${seeds[$SLURM_ARRAY_TASK_ID]}" --gradient-bias-steps 100 --epochs 24 "$@"
