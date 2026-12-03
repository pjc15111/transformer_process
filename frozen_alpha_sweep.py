"""Sweep fixed exponents for the single-alpha, 32-move MNIST baseline."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from lag_attention import run
from mnist import dataset
from path_alpha import PowerLawSolver

ALPHAS = (-4, -2, -1.5, -1, -0.8, -0.6, -0.4, -0.2, 0, 0.25, 0.5, 0.75, 1, 2, 4)
SEEDS = (192571, 842963, 3172931, 6102773)


def sweep_seed(seed):
    torch.set_num_threads(2)
    train, test = [dataset(Path('/tmp/mnist-idx'), s) for s in ('train', 't10k')]
    rows = []
    for alpha in (None, *ALPHAS):
        learn = alpha is None
        solver = PowerLawSolver('path', learn, history_length=32)
        if learn:
            alpha = solver.alpha.item()
        else:
            solver.alpha.fill_(alpha)
        initial = solver.alpha.item()
        row = run(train, test, alpha, 2., learn, solver, seed)
        final = solver.alpha.item()
        assert learn or final == initial
        row.update(final_alpha=final, history_length=32)
        rows.append(row)
        print(seed, learn, alpha, row['test_loss'], flush=True)
    return rows


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for batch in pool.map(sweep_seed, SEEDS) for row in batch]
    with open('frozen_alpha_results.csv', 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row['learn'], row['alpha'], row['seed'])))
