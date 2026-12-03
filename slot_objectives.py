"""Matched objective comparison for the earlier twenty-slot MNIST optimizers."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch import nn

from kv_attention import GeometryAttention
from lag_attention import LagOptimizer, run
from mnist import dataset

SEEDS = (6103729, 192571, 842963, 3172931)
MODELS = ('slots', 'attention', 'attention_ff')


def build(model):
    if model == 'slots':
        return LagOptimizer(.75, 2.)
    # Use the original fully learned Q/K/V operating point.
    solver = GeometryAttention(.5, 1.5, True, True, True)
    if model == 'attention_ff':
        solver.feedforward = nn.Sequential(nn.Linear(9, 16), nn.GELU(), nn.Linear(16, 2))
        nn.init.zeros_(solver.feedforward[-1].weight)
        nn.init.zeros_(solver.feedforward[-1].bias)
        solver.fit.add_param_group({'params': solver.feedforward.parameters(), 'lr': .001})
    return solver


def sweep(seed):
    torch.set_num_threads(2)
    train, test = [dataset(Path('/tmp/mnist-idx'), split) for split in ('train', 't10k')]
    rows = []
    for model in MODELS:
        for objective in ('slope', 'next_loss'):
            torch.manual_seed(seed)
            solver = build(model)
            solver.objective = objective
            alpha = .75 if model == 'slots' else .5
            row = run(train, test, alpha, solver.factor, True, solver, seed)
            del row['weights']  # Geometry attention uses data-dependent weights.
            row.update(model=model, objective=objective,
                       above_floor_fraction=solver.above_floor/solver.history_forecasts)
            rows.append(row)
            print(seed, model, objective, row['test_loss'], flush=True)
    return rows


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for group in pool.map(sweep, SEEDS) for row in group]
    with open('slot_objectives.csv', 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
