"""Compare full and damped single-step forecasts on their own training paths."""
import argparse
import secrets
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from forecast_compare import projection
from mnist import CoordinateSteps, dataset


def run(factor, train, test, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 10))
    opt = CoordinateSteps(model, 0.001, factor)
    order = torch.Generator().manual_seed(seed+1)
    signs = downhill = scored = 0
    sign_counts = {}
    first_slope = None
    slope_error = loss_error = proposal_sq = 0.
    ge = gb = lb = 0.0
    nweights = sum(p.numel() for p in model.parameters())
    nonnegative = 0
    steps = 0
    for _ in range(10):
        for ids in torch.randperm(len(train[1]), generator=order).split(128):
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(train[0][ids].float()/255), train[1][ids])
            loss.backward()
            if opt.forecast is not None:
                actual = projection([p.grad.flatten() for p in model.parameters()], move)
                nonnegative += predicted >= 0
                lb += (opt.previous_loss - loss.item())**2
                for p, old, slope, scale in zip(model.parameters(), previous, opt.slopes, opt.scales):
                    g = p.grad.flatten()
                    ge += (g-slope.detach()*scale).square().sum().item()
                    gb += (g-old).square().sum().item()
                slope_error += (actual - predicted)**2
                if first_slope is None:
                    first_slope = predicted
                pair = (predicted > 0, actual > 0)
                sign_counts[pair] = sign_counts.get(pair, 0) + 1
                signs += (actual > 0) == (predicted > 0)
                downhill += actual < 0
                loss_error += (opt.forecast.item() - loss.item())**2
                scored += 1
            previous = [p.grad.detach().flatten().clone() for p in model.parameters()]
            opt.step(model, loss)
            move = [opt.unit*h[:, 0, -1] for h in opt.history]
            predicted = projection([s.detach()*k for s,k in zip(opt.slopes,opt.scales)], move)
            proposal_sq += sum(d.square().sum().item() for d in move) / factor**2
            steps += 1
    with torch.no_grad():
        logits = torch.cat([model(x.float()/255) for x in test[0].split(512)])
        print(f'first predicted slope={first_slope}, counts (predicted uphill, actual uphill)={sign_counts}')
        print(f'seed={seed} nonnegative={nonnegative} grad={math.sqrt(ge/(scored*nweights)):.7f} '
              f'grad_persistence={math.sqrt(gb/(scored*nweights)):.7f} loss_persistence={math.sqrt(lb/scored):.6f}')
        params = torch.cat([p.flatten() for p in opt.predictor.parameters()])
        print(f'factor={factor} test_loss={F.cross_entropy(logits,test[1]):.5f} '
              f'test_accuracy={(logits.argmax(1)==test[1]).float().mean():.3%} '
              f'sign={signs/scored:.3%} downhill={downhill/scored:.3%} '
              f'slope_rmse={math.sqrt(slope_error/scored):.7f} '
              f'loss_rmse={math.sqrt(loss_error/scored):.6f} '
              f'proposal_rms_norm={math.sqrt(proposal_sq/steps):.6f} '
              f'predictor_weight_norm={params.norm():.5f} forecasts={scored}', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    folder = Path('/tmp/mnist-idx')
    train, test = dataset(folder, 'train'), dataset(folder, 't10k')
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--factors', nargs='+', type=float, default=[1., 0.25])
    args = parser.parse_args()
    for seed in args.seeds or [secrets.randbits(31)]:
        for factor in args.factors:
            run(factor, train, test, seed)
