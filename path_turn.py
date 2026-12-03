"""Scalar path budget with a single transverse gradient-change estimate."""
import math
import torch

from path_alpha import PowerLawSolver


class ScalarPathTurn(PowerLawSolver):
    def __init__(self):
        super().__init__('path', False, history_length=32)
        self.alpha.fill_(.25)
        self.last = None
        self.metrics()

    def metrics(self):
        n = max(1,getattr(self,'steps',0))
        row = {'mean_turn_deg':getattr(self,'angle',0.)/n,
               'mean_move_length':getattr(self,'travel',0.)/n}
        self.steps = 0
        self.angle = self.travel = 0.
        return row

    @torch.no_grad()
    def step(self, grad, loss):
        norm = grad.norm().clamp_min(1e-12)
        u = -grad/norm
        angle = 0.
        if self.last is None:
            distance = self.factor*norm/max(10.,self.floor)
            direction = u
        else:
            previous_grad, actual_move = self.last
            self.history.insert(0,(actual_move,grad-previous_grad))
            self.lengths.insert(0,actual_move.norm())
            del self.history[self.history_length:],self.lengths[self.history_length:]
            d = torch.stack([move.dot(u) for move,_ in self.history])
            rises = torch.stack([rise for _,rise in self.history])
            w = self.history_weights(len(d))
            weighted = w*d
            response = (weighted @ rises + .001*u)/((w*d.square()).sum()+.0001)
            curvature = response.dot(u)
            distance = self.factor*norm/curvature.clamp_min(self.floor)
            # The derivative of a unit direction only depends on the
            # perpendicular component. Predict that direction at half distance.
            transverse = response-curvature*u
            mid = -grad - .5*distance*transverse
            direction = mid/mid.norm().clamp_min(1e-12)
            angle = math.degrees(math.atan2((.5*distance*transverse.norm()).item(),norm.item()))
        move = distance*direction
        self.last = grad,move
        self.steps += 1
        self.angle += angle
        self.travel += move.norm().item()
        return move
