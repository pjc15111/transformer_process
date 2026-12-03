"""Compare move multipliers for the single-alpha, 32-move MNIST baseline."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from lag_attention import run
from mnist import dataset
from path_alpha import PowerLawSolver

MULTIPLIERS = (0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 3, 3.5, 4)
SEEDS = (6103729, 932167, 4789261, 785013)


def sweep_seed(seed):
    torch.set_num_threads(2)
    train, test = [dataset(Path('/tmp/mnist-idx'), s) for s in ('train', 't10k')]
    rows = []
    for multiplier in MULTIPLIERS:
        solver = PowerLawSolver('path', True, history_length=32)
        solver.factor = multiplier
        row = run(train, test, 0.75, multiplier, True, solver, seed)
        row.update(final_alpha=solver.alpha.item(), history_length=32)
        rows.append(row)
        print(seed, multiplier, row['test_loss'], flush=True)
    return rows


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for batch in pool.map(sweep_seed, SEEDS) for row in batch]
    with open('path_multiplier_results.csv', 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row['multiplier'], row['seed'])))
