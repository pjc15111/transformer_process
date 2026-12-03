"""Ten-epoch CPU comparison with a five-interval fractional-memory secant filter."""
import argparse
import csv
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from mnist import CoordinateSteps, dataset, rms


class DyadicHistory:
    """Newest-first blocks. Merge adjacent old intervals by summing increments."""
    def __init__(self, order):
        self.order = order
        self.widths = []
        self.mass = [0., 1.]  # prefix sums of the GL weights on increments
        self.last_weight = 1.
        self.count = 0

    def advance(self):
        self.count += 1
        if self.count >= len(self.mass):
            j = self.count - 1
            self.last_weight *= (j - self.order) / j
            self.mass.append(self.mass[-1] + self.last_weight)
        self.widths.insert(0, 1)
        merges = []
        start = 0
        width = 1
        while True:
            end = start
            while end < len(self.widths) and self.widths[end] == width:
                end += 1
            if end - start < max(2, width) + 2:
                break
            i = end - 2
            self.widths[i:end] = [2 * width]
            merges.append(i)
            start = i
            width *= 2
        # Within a block, approximate each increment by its block mean.
        weights = []
        age = 0
        for width in self.widths:
            weights.append((self.mass[age + width] - self.mass[age]) / width)
            age += width
        return merges, weights


class Fractional:
    def __init__(self, model, order=None, sparse=False, window=5, multiplier=1.0):
        if window < 1:
            raise ValueError("window must be positive")
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("multiplier must be positive and finite")
        self.multiplier = multiplier
        self.window = window
        if sparse and order is None:
            raise ValueError("sparse retention requires a GL order")
        self.layout = DyadicHistory(order) if sparse else None
        self.weights = None
        if order is not None:
            # GL difference of order alpha on levels is the GL difference
            # of order alpha-1 on consecutive increments (constant prehistory).
            self.weights = [1.]
            for j in range(1, window):
                self.weights.append(self.weights[-1] * (j-order) / j)
        self.unit = 0.001
        self.history = [[] for _ in model.parameters()]
        self.previous = None

    @torch.no_grad()
    def step(self, model, loss):
        slopes, moves, gradients = [], [], []
        forecast = loss.item()
        weights = self.weights
        if self.layout and self.previous is not None:
            merges, weights = self.layout.advance()
        for i,p in enumerate(model.parameters()):
            grad = p.grad.flatten()
            scale = rms(grad)
            g = grad/scale
            records = self.history[i]
            if self.previous is not None:
                # Signed coordinate displacement in units of 0.001.
                z, old = self.previous[i]
                records.insert(0,(z,grad-old))
                if self.layout:
                    for j in merges:
                        x1, g1 = records[j]
                        x2, g2 = records[j+1]
                        records[j:j+2] = [(x1+x2, g1+g2)]
                else:
                    del records[self.window:]
            numerator = torch.zeros_like(g)
            denominator = torch.zeros_like(g)
            if self.weights is None:
                distance = torch.zeros_like(g)
                for z, rise in records:
                    end = distance + z.abs()
                    # Integrated inverse-square-root kernel. Fit slope changes
                    # by weighted least squares to suppress tiny noisy secants.
                    weight = end.sqrt() - distance.sqrt()
                    numerator += weight*z*(rise/scale)
                    denominator += weight*z.square()
                    distance = end
            else:
                # Compare the same fractional difference of gradients and positions.
                # For a fixed quadratic g = H*x + b their ratio recovers H
                # before regularization, even when the displacements change sign.
                dx = torch.zeros_like(g)
                dg = torch.zeros_like(g)
                for weight, (z, rise) in zip(weights, records):
                    if self.layout:
                        if weight:
                            dx.add_(z, alpha=weight)
                            dg.add_(rise, alpha=weight)
                    else:
                        dx += weight*z
                        dg += weight*rise
                numerator = dx*(dg/scale)
                denominator = dx.square()
            # Unit-curvature prior, weight 0.1 in normalized coordinates.
            h = ((numerator+0.1)/(denominator+0.1)).clamp_min(0.05)
            z = (-g/h).clamp(-2,2) * self.multiplier
            move = self.unit*z
            p.add_(move.reshape_as(p))
            forecast += (scale*self.unit*(g*z + 0.5*h*z.square()).sum()).item()
            slopes.append(scale*(g+h*z))
            moves.append(move)
            gradients.append((z,grad.clone()))
        self.previous = gradients
        return forecast, slopes, moves


def run(method, train, test, alpha=None, seed=1247389, sparse=False, window=5, multiplier=1.0):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed+1)
    model = nn.Sequential(nn.Flatten(),nn.Linear(784,32),nn.ReLU(),nn.Linear(32,10))
    if method=='fractional':
        opt=Fractional(model, alpha, sparse, window, multiplier)
    elif method=='learned':
        opt=CoordinateSteps(model,0.001)
    elif method=='Adam':
        opt=torch.optim.Adam(model.parameters(),lr=0.001)
    else:
        opt=torch.optim.SGD(model.parameters(),lr=0.1)
    forecast=None
    step_sq=ge=gb=le=lb=hits=downhill=0.
    steps=0
    n=sum(p.numel() for p in model.parameters())
    start=time.monotonic()
    for _ in range(10):
        for ids in torch.randperm(len(train[1]),generator=order).split(128):
            model.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(train[0][ids].float()/255),train[1][ids])
            loss.backward()
            grads=[p.grad.flatten() for p in model.parameters()]
            if forecast is not None:
                le+=(loss.item()-forecast)**2
                lb+=(loss.item()-prev_loss)**2
                obs=sum(torch.dot(g,d).item() for g,d in zip(grads,moves))
                hits+=(obs>0)==(pred>0)
                downhill+=obs<0
                for g,s,old in zip(grads,slopes,previous):
                    ge+=(g-s).square().sum().item()
                    gb+=(g-old).square().sum().item()
            if method=='fractional':
                forecast,slopes,moves=opt.step(model,loss)
            elif method=='learned':
                opt.step(model,loss)
                forecast=opt.forecast.item()
                slopes=[s.detach()*k for s,k in zip(opt.slopes,opt.scales)]
                moves=[opt.unit*h[:,0,-1] for h in opt.history]
            else:
                old_weights=[p.detach().clone() for p in model.parameters()]
                opt.step()
                moves=[(p.detach()-old).flatten() for p,old in zip(model.parameters(),old_weights)]
            if forecast is not None:
                pred=sum(torch.dot(s,d).item() for s,d in zip(slopes,moves))
                previous=[g.detach() for g in grads]
                prev_loss=loss.item()
            step_sq+=sum(d.square().sum().item() for d in moves)
            steps+=1
    with torch.no_grad():
        out=torch.cat([model(x.float()/255) for x in test[0].split(512)])
        result = dict(method=method, order=alpha, seed=seed, seconds=time.monotonic()-start,
                      loss=F.cross_entropy(out,test[1]).item(),
                      accuracy=(out.argmax(1)==test[1]).float().mean().item(),
                      rms=math.sqrt(step_sq/steps))
    if sparse:
        result.update(retained_blocks=len(opt.layout.widths), covered_steps=sum(opt.layout.widths))
    m=steps-1
    if forecast is not None:
        result.update(loss_rmse=math.sqrt(le/m), persistence_loss=math.sqrt(lb/m),
                      gradient_rmse=math.sqrt(ge/(m*n)), persistence_gradient=math.sqrt(gb/(m*n)),
                      sign=hits/m, downhill=downhill/m)
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    folder=Path('/tmp/mnist-idx')
    train,test=dataset(folder,'train'),dataset(folder,'t10k')
    parser = argparse.ArgumentParser()
    parser.add_argument('--sweep', type=Path)
    parser.add_argument('--seed', type=int, default=1247389)
    parser.add_argument('--orders', nargs='+', type=float, help='orders for --sweep')
    parser.add_argument('--sparse', action='store_true', help='retain dyadic blocks across the full history')
    parser.add_argument('--window', type=int, default=5, help='dense GL retention window for --sweep')
    parser.add_argument('--multiplier', type=float, default=1.0, help='scale the bounded fractional step')
    args = parser.parse_args()
    if args.window != 5 and (args.sparse or not args.sweep):
        parser.error('--window requires a dense sweep')
    if args.sparse and not (args.orders and args.sweep):
        parser.error('--sparse requires --sweep and --orders')
    if args.orders and not args.sweep:
        parser.error('--orders requires --sweep')
    if args.sweep:
        with args.sweep.open('w', newline='') as stream:
            orders = args.orders or [None, 0.5, 0.75, 1., 1.25, 1.5, 1.75, 2.]
            for index, alpha in enumerate(orders):
                row = run('fractional',train,test,alpha,args.seed,args.sparse,args.window,args.multiplier)
                row["multiplier"] = args.multiplier
                if not args.sparse:
                    row['window'] = args.window
                if index == 0:
                    writer = csv.DictWriter(stream,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(row,flush=True)
    else:
        for method in ['SGD','Adam','fractional','learned']:
            print(run(method,train,test,seed=args.seed,multiplier=args.multiplier),flush=True)
