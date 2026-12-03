"""Fit one history exponent for the global step-length solver."""
import csv
from pathlib import Path

import torch
from torch import nn

from lag_attention import LagOptimizer, run
from mnist import dataset


class PowerLawSolver(LagOptimizer):
    def __init__(self, metric, learn, knots=None, history_length=20):
        super().__init__(0.75, 2., learn=False, history_length=history_length)
        del self.logits
        self.knots = None if knots is None else torch.tensor(knots, dtype=torch.float32)
        if self.knots is not None:
            if (metric != 'path' or self.knots.ndim != 1 or self.knots.numel() < 2
                    or not torch.isfinite(self.knots).all() or self.knots[0] < 0
                    or not (self.knots.diff() > 0).all()):
                raise ValueError('expected increasing nonnegative path-distance knots')
        initial = torch.tensor(0.75) if self.knots is None else torch.full_like(self.knots,0.75)
        self.alpha = nn.Parameter(initial, requires_grad=learn)
        self.learn = learn
        self.fit = torch.optim.Adam([self.alpha], lr=0.001) if learn else None
        self.metric = metric
        self.lengths = []

    def step(self, grad, loss):
        if self.previous is not None:
            self.lengths.insert(0, self.previous[2].detach())
            del self.lengths[self.history_length:]
        return super().step(grad, loss)

    def exponent(self, ages):
        if self.knots is None:
            return self.alpha
        upper = torch.searchsorted(self.knots, ages).clamp(1, len(self.knots)-1)
        lower = upper-1
        fraction = ((ages-self.knots[lower])/(self.knots[upper]-self.knots[lower])).clamp(0,1)
        return torch.lerp(self.alpha[lower], self.alpha[upper], fraction)

    def history_weights(self, count):
        if self.metric == 'path':
            # Distance traveled since the beginning of each completed move.
            ages = torch.stack(self.lengths[:count]).cumsum(0).clamp_min(1e-12)
        else:
            ages = torch.arange(1,count+1,dtype=self.alpha.dtype)
        return (-self.exponent(ages)*ages.log()).softmax(0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    train,test = [dataset(Path('/tmp/mnist-idx'), split) for split in ('train','t10k')]
    with open('path_alpha_results.csv','w',newline='') as f:
        writer = None
        for metric in ('lag','path'):
            for learn in (False,True):
                solver = PowerLawSolver(metric,learn)
                row = run(train,test,0.75,2.,learn,solver)
                row.update(metric=metric, final_alpha=solver.alpha.item())
                if writer is None:
                    writer = csv.DictWriter(f,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(metric,learn,row['test_loss'],row['accuracy'],row['final_alpha'],flush=True)
