"""Per-scalar temporal attention for MNIST. No cross-weight dot products."""
import argparse
import csv
import time
from itertools import product
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from mnist import dataset, rms


ENCODINGS = ('raw', 'lag', 'travel', 'both')


def history_geometry(dx, gradient, mode):
    # dx is in common update units. Use the current downhill gradient line,
    # available before the solver picks per-weight step lengths.
    direction = -gradient / gradient.norm().clamp_min(1e-12)
    lengths = dx.norm(dim=0)
    unit = lengths.square().mean().sqrt().clamp_min(1e-8)
    mid = 0.5*dx - dx.cumsum(1)
    along = direction @ mid
    radius = mid.norm(dim=0)
    off = (radius.square() - along.square()).clamp_min(0).sqrt()
    travel = (lengths.cumsum(0)-0.5*lengths)/unit
    lag = torch.arange(1,dx.size(1)+1,dtype=dx.dtype)
    columns = [lag/20, along/unit, off/unit, radius/unit, travel]
    for position, enabled in [(lag, mode in ('lag','both')),
                              (travel, mode in ('travel','both'))]:
        if enabled:
            for period in (4, 16):
                phase = position*(2*torch.pi/period)
                columns.extend([phase.sin(), phase.cos()])
    return torch.stack(columns,1)


class ScalarAttention(nn.Module):
    def __init__(self, count, q, k, v, mode=None):
        super().__init__()
        rng = torch.Generator().manual_seed(147)
        # Stable scalar ID = row in flattened parameter order. The age-prior
        # key reads only channel zero; the other channels distinguish IDs.
        ids = torch.randn(count, 4, generator=rng)*0.25
        ids[:,0] = 1
        self.query = nn.Parameter(ids, requires_grad=q)
        self.key = nn.Parameter(torch.zeros(4,4), requires_grad=k)
        self.value = nn.Parameter(torch.zeros(4,2), requires_grad=v)
        if mode is not None:
            width = 5 + 4*(mode in ('lag','both')) + 4*(mode in ('travel','both'))
            self.geometry_k = nn.Parameter(torch.zeros(width,4), requires_grad=k)
            self.geometry_v = nn.Parameter(torch.zeros(width,2), requires_grad=v)
        self.register_buffer('age', torch.arange(1,21).float().log()*-0.5)

    def forward(self, ids, features, geometry=None):
        # features[weight,lag,:] = displacement, gradient change, product, square
        query = self.query[ids]
        coefficients = query @ self.key.T
        scores = torch.bmm(features, coefficients.unsqueeze(2)).squeeze(2)
        scores = scores + query[:,:1]*self.age[:features.size(1)]
        if geometry is not None:
            scores = scores + query @ (geometry @ self.geometry_k).T
        weights = scores.softmax(1)
        pooled = torch.bmm(weights.unsqueeze(1),features).squeeze(1)
        correction = pooled @ self.value
        if geometry is not None:
            correction = correction + weights @ (geometry @ self.geometry_v)
        A = pooled[:,2] + correction[:,0]
        B = pooled[:,3] + correction[:,1]
        return (A+0.1)/(B.clamp_min(0)+0.1)


class WideScalarAttention(nn.Module):
    """Fixed 20D keys with local and shared features in separate channels."""
    def __init__(self, count, mode):
        super().__init__()
        generator = torch.Generator().manual_seed(147)
        self.ids = nn.Parameter(torch.randn(count, 4, generator=generator)*0.25)
        shared = 5 + 4*(mode in ('lag','both')) + 4*(mode in ('travel','both'))
        self.query = nn.Linear(4,20)
        self.value = nn.Linear(4+shared,20,bias=False)
        self.readout = nn.Linear(20,2,bias=False)
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.query.bias)
        nn.init.zeros_(self.readout.weight)
        self.register_buffer('age', -0.5*torch.arange(1,21).float().log())

    def forward(self, ids, dx, dy, geometry):
        # K = [four local channels, shared geometry, zero padding, age prior].
        # Start with a unit query on age. Compute Q.K without tiling geometry.
        q = self.query(self.ids[ids])
        local = torch.stack((dx,dy,dx*dy,dx.square()),dim=-1)
        scores = torch.bmm(local,q[:,:4].unsqueeze(2)).squeeze(2)
        scores = scores + q[:,4:4+geometry.size(1)] @ geometry.T
        scores = scores + (1+q[:,19:20])*self.age[:dx.size(1)]
        weights = scores.softmax(1)
        pooled = torch.bmm(weights.unsqueeze(1),local).squeeze(1)
        # V is linear, so projecting after pooling gives the identical
        # 20D weighted value without materializing per-lag value vectors.
        features = torch.cat([pooled,weights @ geometry],dim=1)
        value = self.value(features)
        correction = self.readout(F.silu(value))
        return (pooled[:,2]+correction[:,0]+0.1)/((pooled[:,3]+correction[:,1]).clamp_min(0)+0.1)


def run(train,test,q,k,v,mode=None,wide=False):
    torch.manual_seed(6103729)
    order = torch.Generator().manual_seed(6103730)
    model = nn.Sequential(nn.Flatten(),nn.Linear(784,32),nn.ReLU(),nn.Linear(32,10))
    params=list(model.parameters())
    n=sum(p.numel() for p in params)
    att=WideScalarAttention(n,mode) if wide else ScalarAttention(n,q,k,v,mode)
    active=[p for p in att.parameters() if p.requires_grad]
    fit=torch.optim.Adam(active,lr=.001) if active else None
    # Compute all forecasts. Replay a reproducible random subset for fitting,
    # to bound auxiliary gradient memory and to avoid retaining the full graph.
    sampling=torch.Generator().manual_seed(9273)
    prev=None
    records=[]
    slope_sq=persist_sq=step_sq=0.
    loss_sq=correct=down=0.
    step=0
    start=time.monotonic()
    for _ in range(10):
        for batch in torch.randperm(len(train[1]),generator=order).split(128):
            model.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(train[0][batch].float()/255),train[1][batch])
            loss.backward()
            gs=[p.grad.flatten() for p in params]
            grad=torch.cat(gs)
            scale=torch.cat([rms(g).expand_as(g) for g in gs])
            g=grad/scale
            if prev is not None:
                old,z,last_scale,next_g,next_loss=prev
                target=grad/last_scale
                if fit and sample_graph is not None:
                    idx,forecast=sample_graph
                    fit.zero_grad(set_to_none=True)
                    F.smooth_l1_loss(forecast,target[idx]).backward()
                    fit.step()
                slope_sq+=(next_g-grad).square().sum().item()
                persist_sq+=(grad-old).square().sum().item()
                correct+=((next_g>0)==(grad>0)).sum().item()
                down+=(grad<0).sum().item()
                loss_sq+=(loss.item()-next_loss)**2
                records.insert(0,(z,grad-old))
                del records[20:]
            sample_graph=None
            if records:
                dx=torch.stack([r[0] for r in records],1)
                dy=torch.stack([r[1] for r in records],1)/scale[:,None]
                geometry = history_geometry(dx, grad, mode) if mode else None
                if wide:
                    with torch.no_grad():
                        h=torch.empty_like(g)
                        for start_idx in range(0,n,4096):
                            part=slice(start_idx,start_idx+4096)
                            h[part]=att(part,dx[part],dy[part],geometry)
                    idx=torch.randint(n,(1024,),generator=sampling)
                    h_sample=att(idx,dx[idx],dy[idx],geometry)
                else:
                    features=torch.stack((dx,dy,dx*dy,dx.square()),2)
                    with torch.no_grad():
                        h=att(slice(None),features,geometry)
                    if fit:
                        idx=torch.randint(n,(1024,),generator=sampling)
                        h_sample=att(idx,features[idx],geometry)
            else:
                h=torch.ones_like(g)
            z=1.5*(-g/h.clamp_min(.05)).clamp(-2,2)
            if fit and records:
                sample_graph=(idx,g[idx]+h_sample*z[idx])
            move=.001*z
            with torch.no_grad():
                for p,delta in zip(params,move.split([p.numel() for p in params])):
                    p.add_(delta.view_as(p))
            prev=(grad,z,scale,scale*(g+h*z),
                  loss.item()+(.001*scale*(g*z+.5*h*z.square())).sum().item())
            step_sq+=move.square().sum().item()
            step+=1
    with torch.no_grad():
        out=torch.cat([model(x.float()/255) for x in test[0].split(512)])
    m=step-1
    return dict(learn_q=q,learn_k=k,learn_v=v,test_loss=F.cross_entropy(out,test[1]).item(),
                accuracy=(out.argmax(1)==test[1]).float().mean().item(),seconds=time.monotonic()-start,
                rms=(step_sq/step)**.5,gradient_rmse=(slope_sq/(m*n))**.5,
                persistence_gradient=(persist_sq/(m*n))**.5,loss_rmse=(loss_sq/m)**.5,
                gradient_sign=correct/(m*n),negative_gradient_fraction=down/(m*n),steps=step)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--shard',type=int,choices=range(4))
    parser.add_argument('--encoding',choices=ENCODINGS)
    args=parser.parse_args()
    if (args.shard is None) == (args.encoding is None):
        parser.error('choose --shard or --encoding')
    torch.set_num_threads(2)
    folder=Path('/tmp/mnist-idx')
    train,test=dataset(folder,'train'),dataset(folder,'t10k')
    if args.encoding:
        row=run(train,test,True,False,True,args.encoding,wide=True)
        row['encoding']=args.encoding
        with open(f'scalar_wide20_{args.encoding}.csv','w',newline='') as output:
            writer=csv.DictWriter(output,fieldnames=row)
            writer.writeheader()
            writer.writerow(row)
        raise SystemExit
    with open(f'/tmp/scalar-qkv-{args.shard}.csv','w',newline='') as f:
        for i,case in enumerate(list(product((False,True),repeat=3))[args.shard::4]):
            row=run(train,test,*case)
            if i==0:
                writer=csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
