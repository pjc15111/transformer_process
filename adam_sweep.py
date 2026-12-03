"""Matched ten-epoch MNIST sweep of Adam's learning rate and moment decays."""
import csv
import math
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from mnist import dataset
from path_multiplier_sweep import SEEDS


def train_case(train, test, seed, lr, beta1, beta2, batch_size=128):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed + 1)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 10))
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(beta1, beta2))
    squared = 0.
    steps = 0
    start = time.monotonic()
    for _ in range(10):
        for ids in torch.randperm(len(train[1]), generator=order).split(batch_size):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(train[0][ids].float()/255), train[1][ids])
            loss.backward()
            before = nn.utils.parameters_to_vector(model.parameters()).detach()
            opt.step()
            after = nn.utils.parameters_to_vector(model.parameters()).detach()
            squared += (after-before).square().sum().item()
            steps += 1
    with torch.no_grad():
        logits = torch.cat([model(x.float()/255) for x in test[0].split(512)])
    return dict(seed=seed, lr=lr, beta1=beta1, beta2=beta2,
                test_loss=F.cross_entropy(logits, test[1]).item(),
                accuracy=(logits.argmax(1)==test[1]).float().mean().item(),
                rms=math.sqrt(squared/steps), seconds=time.monotonic()-start)


def sweep_seed(seed):
    torch.set_num_threads(2)
    train, test = [dataset(Path('/tmp/mnist-idx'), s) for s in ('train','t10k')]
    rows = []
    for lr, b1, b2 in product((0.0003, 0.001, 0.003, 0.006, 0.01), (0.8, 0.9), (0.99, 0.999)):
        row = train_case(train, test, seed, lr, b1, b2)
        rows.append(row)
        print(seed, lr, b1, b2, row['test_loss'], flush=True)
    return rows


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for group in pool.map(sweep_seed, SEEDS) for row in group]
    with open('adam_sweep_results.csv', 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
