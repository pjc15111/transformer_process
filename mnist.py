"""Online learned coordinate steps versus Adam on a small MNIST classifier."""
import argparse
import csv
import gzip
import struct
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def dataset(folder, split):
    def read(name, magic):
        with gzip.open(folder / f'{split}-{name}.gz', 'rb') as stream:
            header, count = struct.unpack('>II', stream.read(8))
            if header != magic:
                raise ValueError('Unexpected IDX header')
            shape = (count,)
            if magic == 2051:
                shape += struct.unpack('>II', stream.read(8))
            return torch.frombuffer(bytearray(stream.read()), dtype=torch.uint8).reshape(shape)
    return read('images-idx3-ubyte', 2051), read('labels-idx1-ubyte', 2049).long()


class Predictor(nn.Module):
    def __init__(self, curvature_floor=0.05):
        super().__init__()
        self.curvature_floor = curvature_floor
        self.context = nn.Sequential(nn.Linear(25, 64), nn.SiLU(), nn.Linear(64, 16))
        self.local = nn.Linear(10, 16)
        self.output = nn.Linear(16, 2)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, history, context):
        features = self.local(history) + self.context(context)
        curvature, third = self.output(F.silu(features)).unbind(-1)
        return F.softplus(curvature) + self.curvature_floor, third.tanh()


def rms(x):
    return x.square().mean().sqrt().clamp_min(1e-8)


class CoordinateSteps:
    def __init__(self, model, unit, step_factor=1.0, curvature_floor=0.05, observer=None):
        self.predictor = Predictor(curvature_floor)
        self.observer = observer
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=0.001)
        if not 0 < step_factor < float("inf"):
            raise ValueError("step_factor must be positive and finite")
        self.predictor_norm_limit = nn.utils.parameters_to_vector(self.predictor.parameters()).detach().norm()
        self.step_factor = step_factor
        self.unit = unit
        self.history = [torch.zeros(p.numel(), 2, 5) for p in model.parameters()]
        self.loss_changes = torch.zeros(5)
        self.previous_loss = None
        self.forecast = None

    def step(self, model, loss):
        gradients = [p.grad.detach().flatten() for p in model.parameters()]
        if self.forecast is not None:
            error = (self.forecast - loss.detach()).square()
            for slope, gradient, scale in zip(self.slopes, gradients, self.scales):
                error = error + F.smooth_l1_loss(slope, gradient / scale) / len(gradients)
            self.optimizer.zero_grad()
            error.backward()
            self.optimizer.step()
            # Project onto the initial L2 ball, independent of damping.
            with torch.no_grad():
                params = list(self.predictor.parameters())
                norm = torch.stack([p.norm() for p in params]).norm()
                shrink = (self.predictor_norm_limit / norm.clamp_min(1e-12)).clamp_max(1)
                for p in params:
                    p.mul_(shrink)
            self.loss_changes = self.loss_changes.roll(-1)
            self.loss_changes[-1] = loss.item() - self.previous_loss
        self.previous_loss = loss.item()
        self.forecast = loss.detach()
        self.slopes, self.scales = [], []
        for p, gradient, history in zip(model.parameters(), gradients, self.history):
            scale = rms(gradient)
            g = gradient / scale
            history[:, 1] = history[:, 1].roll(-1, dims=1)
            history[:, 1, -1] = g
            steps, grads = history.unbind(1)
            context = torch.cat([steps.square().mean(0).sqrt(), grads.abs().mean(0),
                                 (steps * grads).mean(0), grads.sign().mean(0), self.loss_changes])
            curvature, third = self.predictor(history.flatten(1).clone(), context)
            # Solve g + curvature*z + third*z^2/2 = 0 in normalized step units.
            # The stable root reduces to -g/curvature for a quadratic loss.
            with torch.no_grad():
                disc = curvature.square() - 2 * third * g
                root = -2 * g / (curvature + disc.clamp_min(0).sqrt())
                raw = torch.where(disc > 0, root, -g)
                if self.observer is not None:
                    self.observer(curvature, raw)
                z = raw.clamp(-2, 2)
                # Keep derivative units fixed. Scale the bounded proposal once;
                # history and both forecast targets use the executed displacement.
                z = z * self.step_factor
                p.add_(z.reshape_as(p), alpha=self.unit)
                history[:, 0] = steps.roll(-1, dims=1)
                history[:, 0, -1] = z
            change = g*z + curvature*z.square()/2 + third*z.pow(3)/6
            self.forecast = self.forecast + self.unit * scale * change.sum()
            self.slopes.append(g + curvature*z + third*z.square()/2)
            self.scales.append(scale)


def run(method, train, test, epochs, metrics=None, step_factor=1.0, seed=1, sgd_lr=0.1):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 10))
    order = torch.Generator().manual_seed(seed + 1)
    if method == 'learned':
        optimizer = CoordinateSteps(model, 0.001, step_factor)
    elif method == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=sgd_lr)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    start = time.monotonic()
    step = 0
    for epoch in range(epochs):
        for ids in torch.randperm(len(train[1]), generator=order).split(128):
            model.zero_grad(set_to_none=True)
            step += 1
            logits = model(train[0][ids].float()/255)
            loss = F.cross_entropy(logits, train[1][ids])
            loss.backward()
            if method == 'learned':
                optimizer.step(model, loss)
            else:
                optimizer.step()
            if metrics:
                metrics.writerow([method, step, 'train', len(ids), loss.item(),
                                  (logits.argmax(1) == train[1][ids]).float().mean().item()])
            last = step % ((len(train[1]) + 127) // 128) == 0
            if not last and not (metrics and step % 100 == 0):
                continue
            with torch.no_grad():
                logits = torch.cat([model(x.float()/255) for x in test[0].split(512)])
            accuracy = (logits.argmax(1) == test[1]).float().mean().item()
            if metrics:
                metrics.writerow([method, step, 'test', len(test[1]),
                                  F.cross_entropy(logits, test[1]).item(), accuracy])
            if not last:
                continue
            print(f'{method} epoch={epoch+1} test_loss={F.cross_entropy(logits,test[1]):.4f} '
                  f'accuracy={accuracy:.2%} seconds={time.monotonic()-start:.1f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('/tmp/mnist-idx'))
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--metrics', type=Path, help='write batch metrics to CSV')
    parser.add_argument('--step-factor', type=float, default=1.0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train, test = dataset(args.data, 'train'), dataset(args.data, 't10k')
    from contextlib import nullcontext
    with (args.metrics.open('w', newline='') if args.metrics else nullcontext()) as stream:
        writer = csv.writer(stream) if stream else None
        if writer:
            writer.writerow(['optimizer', 'batch', 'split', 'examples', 'loss', 'accuracy'])
        for method in ('sgd', 'adam', 'learned'):
            run(method, train, test, args.epochs, writer, args.step_factor)
