"""Matched path-kernel comparison using fixed knots in weight-space distance."""
import csv
from pathlib import Path

import torch

from lag_attention import run
from mnist import dataset
from path_alpha import PowerLawSolver


KNOTS = [0, 1/16, 1/8, 1/4, 1/2, 1, 2, 4, 8]


if __name__ == '__main__':
    torch.set_num_threads(2)
    folder = Path('/tmp/mnist-idx')
    train, test = [dataset(folder, split) for split in ('train','t10k')]
    with open('piecewise_path_results.csv','w',newline='') as stream:
        for knots in (None, KNOTS):
            solver = PowerLawSolver('path',True,knots)
            row = run(train,test,.75,2.,True,solver)
            row.update(knots=knots,final_alpha=solver.alpha.detach().tolist())
            if knots is None:
                writer = csv.DictWriter(stream,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            print(row,flush=True)
