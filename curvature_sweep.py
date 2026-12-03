"""Paired curvature-floor sweep; sample all weight coordinates every twentieth batch."""
import argparse
import csv
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from mnist import CoordinateSteps, dataset


def measure(train, test, factor, floor, seed):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed+1)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784,32), nn.ReLU(), nn.Linear(32,10))
    opt = CoordinateSteps(model, 0.001, factor, floor)
    total = clipped = 0
    curvature_sum = 0.
    def observe(curvature, raw):
        nonlocal total, clipped, curvature_sum
        total += raw.numel()
        clipped += (raw.abs() > 2).sum().item()
        curvature_sum += curvature.sum().item()

    step = 0
    squared_length_sum = 0.0
    for epoch in range(10):
        for ids in torch.randperm(len(train[1]), generator=order).split(128):
            step += 1
            opt.observer = observe if step % 20 == 0 else None
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(train[0][ids].float()/255),train[1][ids])
            loss.backward()
            opt.step(model,loss)
            # The newest history slot contains the clipped, multiplied update in units of opt.unit.
            squared_length_sum += opt.unit**2 * sum(
                h[:, 0, -1].square().sum().item() for h in opt.history
            )
    with torch.no_grad():
        logits = torch.cat([model(x.float()/255) for x in test[0].split(512)])
        actual_rms = math.sqrt(squared_length_sum / step)
        return [factor,floor,seed,total,curvature_sum/total,clipped/total,
                F.cross_entropy(logits,test[1]).item(),
                (logits.argmax(1)==test[1]).float().mean().item(), actual_rms / factor, actual_rms]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--shard',required=True,type=int,choices=range(4))
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = Path('/tmp/mnist-idx')
    train,test = dataset(data,'train'),dataset(data,'t10k')
    factors = [.25,.75,1,1.05,1.1,1.2,1.4,1.7,2,3,4]
    cases = [(f,h) for f in factors for h in (.05,.001)]
    with args.output.open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['factor','floor','seed','coordinate_samples','mean_curvature',
                         'clip_fraction','test_loss','test_accuracy','pre_multiplier_rms','actual_rms'])
        for factor,floor in cases[args.shard::4]:
            writer.writerow(measure(train,test,factor,floor,5382179))
            stream.flush()
