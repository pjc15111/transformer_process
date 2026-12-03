"""Expanded CIFAR-10 CPU study. Each rank runs a disjoint deterministic shard."""
import argparse
import csv
import fcntl
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
import time

import torch
from cifar10 import load_data, train_case


def grid():
    cases = []
    def add(method, rate, batch, schedule, seed, bank='none', depth=0, q=1., learn=False, tol=.1):
        cases.append(dict(method=method, rate=rate, batch=batch, schedule=schedule, seed=seed,
                          bank=bank, depth=depth, q=q, learn=learn, tol=tol))
    for seed in (23711,49003,76121,104729):
        for batch, schedule in product((128,256,512), ('constant','decay')):
            for rate in (.003,.006,.009,.012):
                add('adam',rate,batch,schedule,seed)
            for rate in (1.75,2.5,3.,4.):
                add('path',rate,batch,schedule,seed)
                for bank,depth in product(('secant','windows','caputo'),(1,4)):
                    add('distance',rate,batch,schedule,seed,bank,depth)
        orders = [(q,False) for q in (.125,.25,.375,.5,.625,.75,.875,1.)]
        orders += [(.25,True),(.75,True)]
        for method,(q,learn),tol,rate,batch in product(('ab','abm'),orders,(.1,.25),(1.75,3.),(128,256)):
            for schedule in ('constant','decay'):
                add(method,rate,batch,schedule,seed,q=q,learn=learn,tol=tol)
    Random(51871).shuffle(cases)
    return cases


def name(case):
    return '-'.join(f'{key}{value}' for key,value in case.items())


def last_row(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows)!=24 or rows[-1]['epoch']!='24':
        raise ValueError(f'incomplete finalized result {path}')
    return rows[-1]


def summarize(root,cases):
    groups = {}
    n = 0
    for case in cases:
        path = root/name(case)/'epochs.csv'
        if path.is_file():
            key = tuple((k,v) for k,v in case.items() if k!='seed')
            groups.setdefault(key,[]).append(last_row(path))
            n += 1
    print(f'Completed {n}/{len(cases)}')
    summary=[]
    for key, rows in groups.items():
        if len(rows)==4:
            summary.append(dict(dict(key),seeds=4,**{k:mean(float(r[k]) for r in rows)
                       for k in ('val_loss','val_accuracy','seconds')}))
    if summary:
        summary.sort(key=lambda r:r['val_loss'])
        with (root/'summary.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=summary[0])
            writer.writeheader()
            writer.writerows(summary)
        print('Lowest four-seed mean validation loss:',summary[0])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rank',type=int,default=0)
    parser.add_argument('--ranks',type=int,default=1)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--data',type=Path,default=Path('data/cifar-10-binary.tar.gz'))
    parser.add_argument('--output',type=Path,default=Path('results/cifar-cpu-expanded'))
    parser.add_argument('--summary',action='store_true')
    args=parser.parse_args()
    cases=grid()
    if args.summary:
        summarize(args.output,cases)
        return
    if not 0<=args.rank<args.ranks or args.threads<1:
        parser.error('invalid rank, rank count or thread count')
    torch.set_num_threads(args.threads)
    data=None
    failures=[]
    for c in cases[args.rank::args.ranks]:
        folder=args.output/name(c)
        folder.mkdir(parents=True,exist_ok=True)
        final=folder/'epochs.csv'
        with (folder/'progress.log').open('a',buffering=1) as log:
            fcntl.flock(log,fcntl.LOCK_EX)
            if final.exists():
                last_row(final)
                continue
            if data is None:
                data=load_data(args.data)
            partial=folder/f'epochs-{time.time_ns()}.partial.csv'
            print('START',name(c),flush=True)
            print('START',partial.name,file=log)
            def progress(epoch,index,total,loss,accuracy,rate):
                print(f'epoch={epoch}/24 batch={index}/{total} loss={loss:.5f} acc={accuracy:.4f} rate={rate:g}',file=log)
            try:
                train_case(*data,c['method'],c['rate'],c['seed'],24,c['batch'],partial,
                           test_final=False,schedule=c['schedule'],substeps=c['depth'],bank=c['bank'],
                           fractional_order=c['q'],learn_order=c['learn'],tolerance=c['tol'],progress=progress)
            except FloatingPointError as exc:
                print('FAILED',exc,file=log)
                failures.append(name(c))
                continue
            partial.rename(final)
            print('DONE',name(c),flush=True)
            print('DONE',file=log)
    if failures:
        raise SystemExit(f'Numerical failures: {failures}')


if __name__=='__main__':
    main()
