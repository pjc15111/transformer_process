"""Compare fixed path-length and Adam settings across MNIST batch sizes."""
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random

import torch

from adam_sweep import train_case
from lag_attention import run
from mnist import dataset
from path_alpha import PowerLawSolver

BATCHES = (16, 32, 64, 128, 256, 512, 1024)
SEEDS = (539311, 823619, 1578671, 2400131)


def init():
    global train, test
    torch.set_num_threads(1)
    train, test = [dataset(Path('/tmp/mnist-idx'), s) for s in ('train', 't10k')]


def evaluate(case):
    batch, seed, method = case
    if method == 'Adam':
        row = train_case(train, test, seed, .003, .9, .999, batch)
    else:
        solver = PowerLawSolver('path', False, history_length=32)
        solver.alpha.fill_(.25)
        solver.factor = 1.75
        row = run(train, test, .25, 1.75, False, solver, seed, batch)
    row.update(batch=batch, method=method)
    return row


if __name__ == '__main__':
    cases = list(product(BATCHES, SEEDS, ('Adam','Path')))
    Random(12345).shuffle(cases)
    with open('batch_comparison.csv','w',newline='') as f, ProcessPoolExecutor(4,initializer=init) as pool:
        writer = csv.DictWriter(f, fieldnames=['batch','method','seed','test_loss','accuracy','seconds','rms'],extrasaction='ignore')
        writer.writeheader()
        for row in pool.map(evaluate,cases):
            writer.writerow(row)
            f.flush()
