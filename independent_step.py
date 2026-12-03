"""Separate the effect of learning predictor parameters and global step size."""
import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import product, repeat
from pathlib import Path

import torch

from lag_attention import run
from mnist import dataset
from path_alpha import PowerLawSolver
from slot_objectives import MODELS, SEEDS, build


def sweep(seed, floor_five=False):
    torch.set_num_threads(2)
    train, test = [dataset(Path('/tmp/mnist-idx'), split) for split in ('train', 't10k')]
    cases = [(model, 5. if floor_five else .5, 'next_loss', params, step)
             for model, params, step in product(('path', *MODELS), (False, True), (False, True))]
    if not floor_five:
        cases += [(model, .5, 'slope', True, False) for model in ('path', *MODELS)]
        cases += [('path', 5., objective, True, False) for objective in ('slope', 'next_loss')]
    rows = []
    for model, floor, objective, params, step in cases:
        torch.manual_seed(seed)
        solver = PowerLawSolver('path', True, history_length=32) if model == 'path' else build(model)
        initial_factor = solver.factor
        solver.floor = floor
        solver.objective = objective
        if not params:
            for group in solver.fit.param_groups:
                for p in group['params']:
                    p.requires_grad_(False)
        if step:
            solver.log_factor = torch.nn.Parameter(torch.tensor(math.log(initial_factor)))
            solver.fit.add_param_group({'params': [solver.log_factor], 'lr': .001})
        solver.learn = params or step
        alpha = .75 if model in ('slots', 'path') else .5
        row = run(train, test, alpha, initial_factor, solver.learn, solver, seed)
        del row['weights']
        row.update(model=model, floor=floor, objective=objective, learn_params=params, learn_step=step,
                   final_factor=solver.log_factor.detach().exp().item() if step else initial_factor,
                   final_alpha=solver.alpha.item() if model == 'path' else '',
                   above_floor_fraction=solver.above_floor/solver.history_forecasts)
        rows.append(row)
        print(seed, model, floor, objective, params, step, row['test_loss'], flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--floor-five", action="store_true", help="run the factorial at floor 5 only")
    args = parser.parse_args()
    output = "independent_step_floor5.csv" if args.floor_five else "independent_step_results.csv"
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for group in pool.map(sweep, SEEDS, repeat(args.floor_five)) for row in group]
    with open(output, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
