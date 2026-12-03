#!/usr/bin/env bash
set -euo pipefail
# Each array covers four seeds and four direction/value-learning ablations.
for rate in 1.5 2.25 3 4 6 9; do
  for execution in first reuse; do
    sbatch --parsable --job-name="dual-${execution}-r${rate}" cifar_dual.sbatch \
      --rate "$rate" --execution "$execution" "$@"
  done
done
