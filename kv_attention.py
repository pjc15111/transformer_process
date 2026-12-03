"""Learned four-dimensional query, independently trainable linear key and value projections."""
import csv
from itertools import product
from pathlib import Path

import torch
from torch import nn
from lag_attention import LagOptimizer, run
from mnist import dataset


class GeometryAttention(LagOptimizer):
    def __init__(self, alpha, factor, learn_k, learn_v, learn_q=True):
        super().__init__(alpha, factor, learn=False)
        self.logits.requires_grad_(False)
        # Zero residuals on top of the prior key and exact secant-value projections.
        self.feedforward = None
        self.initial_query = torch.full((4,), 0.5)
        self.query = nn.Parameter(self.initial_query.clone(), requires_grad=learn_q)
        # Three independent geometric features initially orthogonal to Q.
        self.contrasts = torch.tensor([[1., -1., 0., 0.], [0., 1., -1., 0.],
                                       [0., 0., 1., -1.]])
        self.key = nn.Parameter(torch.zeros(9, 4), requires_grad=learn_k)
        self.value = nn.Parameter(torch.zeros(9, 2), requires_grad=learn_v)
        self.learn = learn_q or learn_k or learn_v
        groups = [{'params': [self.query], 'lr': 0.001}] if learn_q else []
        if learn_k:
            groups.append({'params': [self.key], 'lr': 0.0005, 'eps': 5e-9})
        if learn_v:
            groups.append({'params': [self.value], 'lr': 0.001})
        if groups:
            self.fit = torch.optim.Adam(groups)

    def curvature(self,u):
        moves = torch.stack([move for move,_ in self.history])
        d = torch.stack([move.dot(u) for move,_ in self.history])
        y = torch.stack([rise.dot(u) for _,rise in self.history])
        lengths = moves.norm(dim=1)
        reach = lengths.square().mean().sqrt().clamp_min(1e-8)
        slope_scale = y.square().mean().sqrt().clamp_min(1e-8)
        midpoints = 0.5*moves - moves.cumsum(0)
        along = midpoints @ u
        off = (midpoints-along[:,None]*u).norm(dim=1)
        travel = lengths.cumsum(0) - 0.5*lengths
        age = torch.arange(1,len(d)+1).float().log()
        dx, dy = d/reach, y/slope_scale
        tokens = torch.stack([dx,dy,dx*dy,dx.square(),d/lengths.clamp_min(1e-8),
                              along/reach,off/reach,travel/reach,age], dim=1)
        # Factored dot product preserves the old lag scores exactly at initialization.
        scores = self.logits[:len(d)] * self.initial_query.dot(self.query)
        scores = scores + tokens[:, 4:7] @ (self.contrasts @ self.query)
        w = (scores + (tokens @ self.key) @ self.query).softmax(0)
        correction = w @ (tokens @ self.value)
        if self.feedforward is not None:
            correction = correction + self.feedforward(w @ tokens)
        # Residual units are dy*dx and dx^2. Preserve baseline operation order.
        A = (w*d*y).sum() + correction[0]*(reach*slope_scale)
        B = (w*d.square()).sum() + correction[1]*reach.square()
        ridge = 1e-4
        return (A + ridge*10)/(B.clamp_min(0) + ridge)


def check_initialization():
    g = torch.Generator().manual_seed(3)
    history = [(torch.randn(30,generator=g),torch.randn(30,generator=g)) for _ in range(20)]
    u = torch.randn(30,generator=g)
    u /= u.norm()
    original = LagOptimizer(.5,1.5,False)
    original.history = history
    for q,k,v in product((False,True), repeat=3):
        model = GeometryAttention(.5,1.5,k,v,q)
        model.history = history
        torch.testing.assert_close(model.curvature(u),original.curvature(u),rtol=0,atol=0)


if __name__=='__main__':
    torch.set_num_threads(2)
    check_initialization()
    folder = Path('/tmp/mnist-idx')
    train,test = dataset(folder,'train'),dataset(folder,'t10k')
    with open('qkv_factorial.csv','w',newline='') as f:
        for i,(q,k,v) in enumerate(product((False,True), repeat=3)):
            opt = GeometryAttention(.5,1.5,k,v,q)
            row = run(train,test,.5,1.5,opt.learn,optimizer=opt)
            del row['weights']
            row.update(learn_q=q,query_delta=(opt.query-opt.initial_query).detach().norm().item(),
                       query=" ".join(map(str,opt.query.detach().tolist())),learn_k=k,learn_v=v,key_delta=opt.key.detach().norm().item(),
                       value_delta=opt.value.detach().norm().item())
            if i==0:
                writer=csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row,flush=True)
