#!/bin/bash -l
#SBATCH --job-name=cifar-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --array=0-511
#SBATCH --time=02:00:00
#SBATCH --output=cifar-cpu-%A_%a.out
#SBATCH --error=cifar-cpu-%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load "${PYTHON_MODULE:-python/3.12}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CUDA_VISIBLE_DEVICES=""
exec srun --cpu-bind=cores bash -c '
  rank=$((2 * SLURM_ARRAY_TASK_ID + SLURM_PROCID))
  exec "${PYTHON_BIN:-.venv-hpc/bin/python}" -u cifar_cpu_sweep.py --rank "$rank" --ranks 1024 --threads "$SLURM_CPUS_PER_TASK" "$@"
' bash "$@"
