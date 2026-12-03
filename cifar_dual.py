"""Matched CPU ablation of counterfactual direction and value learning."""
import argparse
import csv
import math
import time
from itertools import product
from pathlib import Path

import torch
from cifar10 import load_data, train_case


if __name__=='__main__':
    cases=list(product((23711,49003,76121,104729),('fixed','direction','value','both')))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index',type=int,choices=range(len(cases)))
    parser.add_argument('--threads',type=int,default=16)
    parser.add_argument('--data',type=Path,default=Path('data/cifar-10-binary.tar.gz'))
    parser.add_argument('--output',type=Path,default=Path('results/cifar-dual-adams'))
    parser.add_argument('--rate',type=float,default=3.,help='initial total travel multiplier')
    parser.add_argument('--execution',choices=('leaf','first','reuse'),default='leaf')
    args=parser.parse_args()
    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error('--rate must be positive and finite')
    seed,mode=cases[args.index]
    torch.set_num_threads(args.threads)
    root=args.output if args.rate==3. else args.output/f'rate-{args.rate}'
    if args.execution!='leaf':
        root=root/args.execution
    folder=root/f'{args.index:02d}-seed{seed}-{mode}'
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
    train_case(*load_data(args.data),'dual-adams',args.rate,seed,24,256,partial,test_final=False,schedule='decay',
               mixture_mode=mode,probe_every=20,execution=args.execution,progress=progress)
    partial.rename(final)
