"""Integrate a directional forecast along the current negative gradient."""
import argparse
import csv
from pathlib import Path

import torch

from lag_attention import run
from mnist import dataset
from path_alpha import PowerLawSolver


class IntegratedSolver(PowerLawSolver):
    def __init__(self, depth):
        super().__init__('path', True, history_length=32)
        if depth < 1:
            raise ValueError('depth must be positive')
        self.depth = depth

    def forecast(self, u, norm, initial):
        if self.depth == 1 or not self.history:
            return super().forecast(u, norm, initial)
        # Temporary scalar projections suffice because the ray stays fixed.
        d = torch.stack([move.dot(u) for move, _ in self.history])
        y = torch.stack([rise.dot(u) for _, rise in self.history])
        lengths = torch.stack(self.lengths)
        distance = norm.new_zeros(())
        change = norm.new_zeros(())
        slope = initial
        for i in range(self.depth):
            ages = lengths.cumsum(0).clamp_min(1e-12)
            weights = (-self.alpha * ages.log()).softmax(0)
            curvature = ((weights*d*y).sum()+0.001)/((weights*d.square()).sum()+0.0001)
            # Split the original multiplier budget. Constant curvature then
            # reproduces the one-step distance at every integration depth.
            step = (self.factor/self.depth)*norm/curvature.detach().clamp_min(5.)
            rise = curvature*step
            change = change + (slope.detach()+0.5*rise.detach())*step
            slope = slope + rise
            distance = distance + step
            if i+1 < self.depth:
                d = torch.cat((step.view(1), d))[:self.history_length]
                y = torch.cat((rise.view(1), y))[:self.history_length]
                lengths = torch.cat((step.view(1), lengths))[:self.history_length]
        return distance, slope, change


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train, test = [dataset(Path('/tmp/mnist-idx'), split) for split in ('train','t10k')]
    with args.output.open('w', newline='') as output:
        for depth in (1, 2, 4):
            solver = IntegratedSolver(depth)
            row = run(train, test, 0.75, 2., True, solver, args.seed)
            row.update(depth=depth, final_alpha=solver.alpha.item())
            if depth == 1:
                writer = csv.DictWriter(output, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            output.flush()
