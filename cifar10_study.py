"""Screen optimizer settings on validation loss, then compare on fresh seeds."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from cifar10 import load_data, train_case

RATES = {'adam': (.001, .003, .006), 'path': (.75, 1.75, 3.)}


def initialize(archive, threads):
    global train, test
    torch.set_num_threads(threads)
    train, test = load_data(archive)


def run(case):
    folder, phase, method, rate, seed, epochs = case
    output = folder / f'{phase}-{method}-{rate:g}-{seed}.csv'
    if output.exists():
        with output.open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) == epochs and int(rows[-1]['epoch']) == epochs:
            return rows[-1]
        raise ValueError(f'Incomplete run in {output}. Move it aside before retrying.')
    return train_case(train, test, method, rate, seed, epochs, 128, output, phase!='screen',
                      'decay' if phase=='decay' else 'constant')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results/cifar10'))
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=initialize,
                             initargs=(args.data,args.threads)) as pool:
        cases = [(args.output, 'screen', method, rates[i], 8179, 10)
                 for i in range(3) for method, rates in RATES.items()]
        screening = list(pool.map(run, cases))
        selected = {method: float(min((r for r in screening if r['method']==method),
                                      key=lambda r:float(r['val_loss']))['rate'])
                    for method in RATES}
        cases = [(args.output,'confirm',method,rate,seed,24)
                 for seed in (23711,49003,76121) for method,rate in selected.items()]
        cases += [(args.output,'decay',method,rate,seed,24)
                  for seed in (23711,49003,76121) for method,rate in selected.items()]
        list(pool.map(run, cases))
