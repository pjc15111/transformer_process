"""Fixed path-length alpha and move multiplier on two matched MNIST seeds."""
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import torch

from lag_attention import run
from mnist import dataset
from path_alpha import PowerLawSolver

ALPHAS = (-2, -1, -.6, 0, .25, .75, 2)
FACTORS = (.5, 1, 1.5, 1.75, 2, 2.25, 3, 4)
SEEDS = (192571, 842963)


def init():
    global train, test
    torch.set_num_threads(1)
    train, test = [dataset(Path('/tmp/mnist-idx'), s) for s in ('train', 't10k')]


def evaluate(case):
    alpha, factor, seed = case
    solver = PowerLawSolver('path', False, history_length=32)
    solver.alpha.fill_(alpha)
    solver.factor = factor
    row = run(train, test, alpha, factor, False, solver, seed)
    return row


if __name__ == '__main__':
    keys = ('alpha','multiplier','seed','test_loss','accuracy','rms','seconds','source')
    cases = product(ALPHAS, FACTORS, SEEDS)
    with open('path_alpha_grid.csv','w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        with ProcessPoolExecutor(4, initializer=init) as pool:
            for row in pool.map(evaluate, cases):
                writer.writerow(dict(row, source='new'))
                stream.flush()
