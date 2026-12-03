"""Compare vertical slope calibration with horizontal stretch on fixed MNIST rays."""
import csv
import math
from pathlib import Path
from statistics import median

import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F

from mnist import CoordinateSteps, dataset

GRID = [i/4 for i in range(33)]


def probe_seed(seed, data, writer):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed + 1)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 10))
    opt = CoordinateSteps(model, 0.001)
    curves = []
    step = 0
    images, labels = data
    for _ in range(10):
        for ids in torch.randperm(len(labels), generator=order).split(128):
            step += 1
            x, y = images[ids].float()/255, labels[ids]
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            if step % 100:
                opt.step(model, loss)
                continue
            origin = {k:p.detach().clone() for k,p in model.named_parameters()}
            outputs = []
            def capture(module, inputs, result):
                outputs.append(tuple(v.detach() for v in result))
            handle = opt.predictor.register_forward_hook(capture)
            try:
                opt.step(model, loss)
            finally:
                handle.remove()
            direction = {}
            a = b = c = 0.
            for ((name,p), (h,j), history, scale) in zip(model.named_parameters(), outputs, opt.history, opt.scales):
                z = history[:, 0, -1]
                direction[name] = opt.unit*z.reshape_as(p)
                a += (direction[name]*p.grad).sum().item()
                b += (opt.unit*scale*(h*z.square()).sum()).item()
                c += (0.5*opt.unit*scale*(j*z.pow(3)).sum()).item()
            # Differentiating w.r.t. the scalar t gives the true directional slope.
            actual = []
            for t in GRID:
                distance = torch.tensor(t, requires_grad=True)
                weights = {k:v+distance*direction[k] for k,v in origin.items()}
                value = F.cross_entropy(functional_call(model, weights, (x,)), y)
                slope = torch.autograd.grad(value, distance)[0].item()
                actual.append(slope)
                writer.writerow([seed, step, t, a, b, c, slope])
            assert math.isclose(actual[0], a, rel_tol=1e-4, abs_tol=1e-7)
            curves.append((a,b,c,actual))
    return curves


def pairs(curves, stretch):
    for a,b,c,actual in curves:
        for t,obs in zip(GRID[1:9], actual[1:9]):
            u = t/stretch
            yield a+b*u+c*u*u, obs


def rmse(curves, gain=1., stretch=1.):
    errors = [(gain*p-y)**2 for p,y in pairs(curves,stretch)]
    return math.sqrt(sum(errors)/len(errors))


def crossing(values):
    for i,(a,b) in enumerate(zip(values, values[1:])):
        if a < 0 <= b:
            return GRID[i]+0.25*(-a)/(b-a)


if __name__ == '__main__':
    torch.set_num_threads(2)
    data = dataset(Path('/tmp/mnist-idx'), 'train')
    with open('calibration_probes.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seed','batch','distance','constant','linear','quadratic','measured_slope'])
        train = probe_seed(193207, data, writer)
        test = probe_seed(841593, data, writer)
    points = list(pairs(train,1.))
    gain = max(0.,sum(p*y for p,y in points)/sum(p*p for p,y in points))
    stretch = min([2**(i/64) for i in range(-320,321)],key=lambda k:rmse(train,stretch=k))
    for label,g,k in [('raw',1,1),('vertical',gain,1),('stretch1.5',1,1.5),('fitted stretch',1,stretch)]:
        print(label,g,k,'held-out RMSE',rmse(test,g,k))
    ratios = []
    observed = 0
    for a,b,c,actual in test:
        pred = crossing([a+b*t+c*t*t for t in GRID])
        truth = crossing(actual)
        observed += truth is not None
        if truth and pred:
            ratios.append(truth/pred)
    print('observed crossings',observed,'of',len(test),'paired',len(ratios),
          'median distance ratio',median(ratios) if ratios else None)
