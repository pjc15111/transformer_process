"""Compare endpoint forecasts along identical executed MNIST updates."""
import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from mnist import CoordinateSteps, dataset, rms


@torch.no_grad()
def simulate(opt, histories, gradients, moves, initial_loss, parts):
    changes = opt.loss_changes.clone()
    histories = [h.clone() for h in histories]
    loss = initial_loss
    for _ in range(parts):
        next_gradients = []
        change = 0.0
        for history, grad, move in zip(histories, gradients, moves):
            scale = rms(grad)
            g = grad / scale
            steps, grads = history.unbind(1)
            grads.copy_(grads.roll(-1, 1))
            grads[:, -1] = g
            context = torch.cat([steps.square().mean(0).sqrt(), grads.abs().mean(0),
                                 (steps * grads).mean(0), grads.sign().mean(0), changes])
            curvature, third = opt.predictor(history.flatten(1), context)
            z = move / parts
            delta = g*z + curvature*z.square()/2 + third*z.pow(3)/6
            change += (opt.unit * scale * delta.sum()).item()
            next_gradients.append(scale * (g + curvature*z + third*z.square()/2))
            steps.copy_(steps.roll(-1, 1))
            steps[:, -1] = z
        gradients = next_gradients
        changes = changes.roll(-1)
        changes[-1] = change
        loss += change
    return loss, gradients


def projection(gradients, direction):
    return sum(torch.dot(g, d).item() for g, d in zip(gradients, direction))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('/tmp/mnist-idx'))
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(1)
    images, labels = dataset(args.data, 'train')
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 10))
    opt = CoordinateSteps(model, 0.001)
    order = torch.Generator().manual_seed(2)
    pending = {}
    scores = {method: [0., 0., 0., 0] for method in ('single', 'quarter')}
    count = 0
    weights = sum(p.numel() for p in model.parameters())
    for epoch in range(args.epochs):
        for ids in torch.randperm(len(labels), generator=order).split(128):
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images[ids].float()/255), labels[ids])
            loss.backward()
            gradients = [p.grad.detach().flatten() for p in model.parameters()]
            if pending:
                actual = projection(gradients, direction)
                for method, (value, forecast) in pending.items():
                    slope = projection(forecast, direction)
                    score = scores[method]
                    score[0] += (actual - slope)**2
                    score[1] += (loss.item() - value)**2
                    score[2] += sum((g-f).square().sum().item() for g,f in zip(gradients,forecast))
                    score[3] += (slope > 0) == (actual > 0)
                count += 1
            history = [h.clone() for h in opt.history]
            opt.step(model, loss)
            moves = [h[:, 0, -1].clone() for h in opt.history]
            direction = [opt.unit*z for z in moves]  # derivative w.r.t. fraction of executed move
            pending['single'] = (opt.forecast.item(), [s.detach()*k for s,k in zip(opt.slopes,opt.scales)])
            if count == 0:
                value, check = simulate(opt, history, gradients, moves, loss.item(), 1)
                assert abs(value-opt.forecast.item()) < 1e-5
                for a,b in zip(check,pending['single'][1]):
                    torch.testing.assert_close(a,b)
            pending['quarter'] = simulate(opt, history, gradients, moves, loss.item(), 4)
        print(f'epoch={epoch+1} scored={count}', flush=True)
    for method,(s,l,g,hits) in scores.items():
        print(f'{method}: slope_rmse={math.sqrt(s/count):.7f} loss_rmse={math.sqrt(l/count):.7f} '
              f'gradient_rmse={math.sqrt(g/(count*weights)):.7f} slope_sign={hits/count:.2%}')


if __name__ == '__main__':
    main()
