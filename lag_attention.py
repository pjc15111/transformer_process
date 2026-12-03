"""Learn one global directional curvature from twenty lag-weighted secants."""
import argparse
import csv
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from mnist import dataset


class LagOptimizer:
    def __init__(self, alpha, factor, learn=True, history_length=20):
        if history_length < 1:
            raise ValueError("history_length must be positive")
        self.history_length = history_length
        # Finite positive power-law prior on lag, defined even above order one.
        self.logits = nn.Parameter(-alpha * torch.arange(1,history_length+1).float().log())
        self.fit = torch.optim.Adam([self.logits], lr=0.001)
        self.learn = learn
        self.factor = factor
        self.floor = 5.
        self.log_factor = None
        self.history = []
        self.previous = None
        self.objective = "slope"
        self.move_graph = None
        self.above_floor = 0
        self.history_forecasts = 0
        self.error = [0.] * 8

    def step(self, grad, loss):
        if self.previous is not None:
            g, u, distance, prediction, loss_prediction, old_loss = self.previous
            actual = torch.dot(grad,u)
            error = prediction - actual
            if self.objective == "next_loss":
                # The next batch supplies dL/d(distance) on the previous ray.
                signal = self.move_graph
            else:
                signal = error.square()
            if self.learn and signal is not None and signal.requires_grad:
                self.fit.zero_grad()
                signal.backward(actual.detach() if self.objective == "next_loss" else None)
                self.fit.step()
            rise = grad-g
            self.history.insert(0,(distance*u,rise))
            del self.history[self.history_length:]
            # Only the directional component of the next gradient is predicted.
            initial = g.dot(u)
            metrics = [error.item()**2,(initial-actual).item()**2,
                       (loss_prediction-loss)**2,(old_loss-loss)**2,
                       int((prediction.item()>0)==(actual.item()>0)),
                       int(actual.item()<0),int(prediction.item()>0),1]
            self.error = [a+b for a,b in zip(self.error,metrics)]
        norm = grad.norm().clamp_min(1e-12)
        u = -grad/norm
        initial = grad.dot(u)
        distance, prediction, change = self.forecast(u, norm, initial)
        self.previous = grad,u,distance,prediction,loss + change.item(),loss
        return distance*u

    def forecast(self, u, norm, initial):
        # H=10 gives an SGD learning rate of 0.1 before history is available.
        H = norm.new_tensor(10.)
        if self.history:
            H = self.curvature(u)
        # The curvature floor bounds the effective learning rate.
        if self.history:
            self.history_forecasts += 1
            self.above_floor += int(H.detach().item() > self.floor)
        factor = self.factor if self.log_factor is None else self.log_factor.exp()
        distance = factor * norm / H.clamp_min(self.floor)
        self.move_graph = distance if self.objective == "next_loss" else None
        distance = distance.detach()
        prediction = initial + H*distance
        return distance, prediction, initial*distance + 0.5*H.detach()*distance.square()

    def history_weights(self, count):
        return self.logits[:count].softmax(0)

    def curvature(self,u):
        d = torch.stack([delta.dot(u) for delta,_ in self.history])
        y = torch.stack([rise.dot(u) for _,rise in self.history])
        w = self.history_weights(len(d))
        ridge = 1e-4
        return ((w*d*y).sum() + ridge*10) / ((w*d.square()).sum()+ridge)


def run(train,test,alpha,factor,learn,optimizer=None,seed=6103729,batch_size=128):
    import time
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed+1)
    model = nn.Sequential(nn.Flatten(),nn.Linear(784,32),nn.ReLU(),nn.Linear(32,10))
    opt = optimizer if optimizer is not None else LagOptimizer(alpha,factor,learn)
    start = time.monotonic()
    squared = 0.
    for _ in range(10):
        for ids in torch.randperm(len(train[1]),generator=order).split(batch_size):
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(train[0][ids].float()/255),train[1][ids])
            loss.backward()
            grad = torch.cat([p.grad.flatten() for p in model.parameters()])
            move = opt.step(grad,loss.item())
            with torch.no_grad():
                offset = 0
                for p in model.parameters():
                    p.add_(move[offset:offset+p.numel()].view_as(p))
                    offset += p.numel()
            squared += move.square().sum().item()
    with torch.no_grad():
        logits = torch.cat([model(x.float()/255) for x in test[0].split(512)])
    slope,baseline,loss_err,loss_base,sign,down,up,n = opt.error
    return dict(alpha=alpha,multiplier=factor,learn=learn,seed=seed,
                seconds=time.monotonic()-start,test_loss=F.cross_entropy(logits,test[1]).item(),
                accuracy=(logits.argmax(1)==test[1]).float().mean().item(),
                rms=math.sqrt(squared/(n+1)),slope_rmse=math.sqrt(slope/n),
                persistence_slope=math.sqrt(baseline/n),loss_rmse=math.sqrt(loss_err/n),
                persistence_loss=math.sqrt(loss_base/n),sign_acc=sign/n,downhill=down/n,
                predicted_uphill=up/n,forecasts=n,
                weights=' '.join(f'{x:.7g}' for x in opt.history_weights(len(opt.history)).detach().tolist()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard',type=int,choices=range(4),required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    folder=Path('/tmp/mnist-idx')
    train,test=dataset(folder,'train'),dataset(folder,'t10k')
    cases=[(a,m,True) for a in [0,.25,.5,.75,1,2] for m in [.25,.5,1,1.25,1.5,2]]
    cases += [(a,1.5,False) for a in [0,.5]]
    with args.output.open('w',newline='') as f:
        for i,case in enumerate(cases[args.shard::4]):
            row=run(train,test,*case)
            if i==0:
                writer=csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
