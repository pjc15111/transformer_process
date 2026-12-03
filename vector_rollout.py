"""Explicit midpoint integration of a history-based vector gradient forecast."""
import torch

from path_alpha import PowerLawSolver


class VectorMidpointSolver(PowerLawSolver):
    def __init__(self, substeps=4):
        super().__init__('path', False, history_length=32)
        if substeps < 1:
            raise ValueError('substeps must be positive')
        self.alpha.fill_(.25)
        self.substeps = substeps
        self.last_move = None
        self.last_grad = None

    def _stage(self, grad, moves, rises, weights):
        norm = grad.norm()
        direction = -grad / norm.clamp_min(1e-12)
        projected = moves @ direction
        weighted = weights * projected
        ridge = 1e-4
        # Fit the full gradient change per unit distance along this direction.
        # Projecting this vector onto direction recovers the scalar secant fit.
        response = (rises.T @ weighted + ridge * 10 * direction) / (
            projected.dot(weighted) + ridge)
        speed = norm / direction.dot(response).clamp_min(self.floor)
        return speed * direction, speed * response

    @torch.no_grad()
    def step(self, grad, loss):
        if self.last_move is None:
            move = -self.factor * grad / max(10., self.floor)
        else:
            self.history.insert(0, (self.last_move, grad - self.last_grad))
            self.lengths.insert(0, self.last_move.norm())
            del self.history[self.history_length:]
            del self.lengths[self.history_length:]
            moves = torch.stack([s for s, _ in self.history])
            rises = torch.stack([y for _, y in self.history])
            weights = self.history_weights(len(self.history))
            dt = self.factor / self.substeps
            predicted = grad
            move = torch.zeros_like(grad)
            for _ in range(self.substeps):
                _, initial_rise = self._stage(predicted, moves, rises, weights)
                midpoint_grad = predicted + (.5 * dt) * initial_rise
                velocity, midpoint_rise = self._stage(midpoint_grad, moves, rises, weights)
                move.add_(velocity, alpha=dt)
                predicted = predicted + dt * midpoint_rise
        self.last_grad = grad.detach().clone()
        self.last_move = move.detach().clone()
        return move
