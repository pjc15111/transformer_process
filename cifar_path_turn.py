"""Matched straight and turning scalar-path CIFAR-10 comparisons."""
import argparse
import csv
import time
from itertools import product
from pathlib import Path

import torch
from cifar10 import load_data, train_case


if __name__=='__main__':
    cases=list(product((23711,49003,76121,104729),('path','path-turn'),(3.,4.)))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index',type=int,choices=range(len(cases)))
    parser.add_argument('--threads',type=int,default=16)
    parser.add_argument('--data',type=Path,default=Path('data/cifar-10-binary.tar.gz'))
    parser.add_argument('--output',type=Path,default=Path('results/cifar-path-turn'))
    args=parser.parse_args()
    seed,method,rate=cases[args.index]
    torch.set_num_threads(args.threads)
    folder=args.output/f'{args.index:02d}-seed{seed}-{method}-r{rate:g}'
    folder.mkdir(parents=True,exist_ok=True)
    final=folder/'epochs.csv'
    if final.exists():
        with final.open() as stream: rows=list(csv.DictReader(stream))
        if len(rows)==24 and rows[-1]['epoch']=='24':
            print('Already complete',final)
            raise SystemExit
        raise ValueError(f'Incomplete final output {final}')
    partial=folder/f'epochs-{time.time_ns()}.partial.csv'
    def progress(epoch,batch,total,loss,acc,rate):
        print(f'epoch={epoch}/24 batch={batch}/{total} loss={loss:.5f} accuracy={acc:.5f} rate={rate:g}',flush=True)
    train_case(*load_data(args.data),method,rate,seed,24,128,partial,test_final=False,schedule='decay',progress=progress)
    partial.rename(final)
