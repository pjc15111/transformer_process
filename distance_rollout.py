"""Midpoint integration in traveled distance using observed gradient changes."""
import torch

from path_alpha import PowerLawSolver


def history_features(rises, lengths, bank):
    """Rows are normalized Caputo derivatives or average slopes on nested windows."""
    # Rows are newest first. Accumulate interval ages in double precision.
    widths = lengths.double()
    far = widths.cumsum(0)
    near = torch.cat((far.new_zeros(1), far[:-1]))
    span = far[-1].clamp_min(1e-12)
    # Zero-length records have no observed derivative with respect to distance.
    slopes = torch.where(lengths[:, None] > 0,
                         rises / lengths[:, None].clamp_min(1e-30), 0.)
    orders = far.new_tensor([.25, .5, .75])
    if bank == 'caputo':
        # Gamma(2-order)*span**(order-1) times the Caputo integral.
        powers = 1-orders[:, None]
        masses = (far/span).pow(powers) - (near/span).pow(powers)
        # Order one is the left derivative on the last nonempty interval.
        last = ((widths > 0) & ((widths > 0).cumsum(0) == 1)).double()
        masses = torch.cat((masses, last[None]))
    else:
        windows = span * far.new_tensor([1., .5, .25, .125])[:, None]
        masses = (far.minimum(windows)-near.minimum(windows))/windows
    # Equal mixing is fixed across both banks; all four features agree on a
    # constant pathwise rate. Linearity lets us pool before the matrix product.
    return masses.mean(0).to(rises.dtype) @ slopes


class DistanceRollout(PowerLawSolver):
    def __init__(self, bank, substeps):
        super().__init__('path', False, history_length=32)
        if bank not in ('secant', 'windows', 'caputo') or substeps < 1:
            raise ValueError('invalid history bank or integration depth')
        self.bank = bank
        self.substeps = substeps
        self.last = None
        self.alpha.fill_(.25)

    @torch.no_grad()
    def step(self, grad, loss):
        if self.last is None:
            move = -self.factor * grad / max(10., self.floor)
        else:
            previous, displacement = self.last
            self.history.insert(0, (displacement, grad-previous))
            self.lengths.insert(0, displacement.norm())
            del self.history[self.history_length:]
            del self.lengths[self.history_length:]
            moves = torch.stack([s for s, _ in self.history])
            rises = torch.stack([y for _, y in self.history])
            lengths = torch.stack(self.lengths)
            weights = self.history_weights(len(lengths))
            tangent = displacement / lengths[0].clamp_min(1e-12)
            feature = None if self.bank == 'secant' else history_features(rises, lengths, self.bank)

            def stage(g):
                u = -g / g.norm().clamp_min(1e-12)
                projected = moves @ u
                coeff = projected * weights
                response = (rises.T @ coeff + .001*u) / (projected.dot(coeff)+.0001)
                if feature is not None:
                    alignment = u.dot(tangent).clamp(-1., 1.)
                    response = (1-alignment.abs())*response + alignment*feature
                return u, response

            # Same distance budget for all banks, estimated along the initial
            # downhill ray by the original scalar fit.
            norm = grad.norm()
            u = -grad / norm.clamp_min(1e-12)
            d = moves @ u
            curvature = ((weights*d).dot(rises @ u)+.001)/((weights*d).dot(d)+.0001)
            ds = self.factor * norm / (self.substeps * curvature.clamp_min(self.floor))
            move = torch.zeros_like(grad)
            predicted = grad
            for _ in range(self.substeps):
                _, rise = stage(predicted)
                direction, rise_mid = stage(predicted + .5*ds*rise)
                move += ds*direction
                predicted = predicted + ds*rise_mid
        self.last = grad.detach(), move.detach()
        return move
