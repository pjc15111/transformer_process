"""Ten-epoch matched MNIST sweep for the one-exponent path-length optimizer."""
import argparse
import csv
from itertools import product
from pathlib import Path

import torch
from path_alpha import PowerLawSolver
from lag_attention import run
from mnist import dataset


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard', type=int, choices=range(4), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train, test = [dataset(Path('/tmp/mnist-idx'), split) for split in ('train','t10k')]
    cases = list(product([1, 2, 4, 8, 16, 20, 32, 64, 128], [6103729, 932167, 4789261]))
    with args.output.open('w', newline='') as stream:
        for i,(length,seed) in enumerate(cases[args.shard::4]):
            opt = PowerLawSolver('path', True, history_length=length)
            row = run(train,test,0.75,2.,True,opt,seed)
            assert len(opt.history)==len(opt.lengths)==length
            row.update(history_length=length,final_alpha=opt.alpha.item())
            if i==0:
                writer=csv.DictWriter(stream,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
