"""Online coordinate-shared proposal experts. Only real transitions supply labels."""
import math

import torch
from torch import nn
from torch.nn import functional as F

NAMES = ('weight_mlp','weight_gru','weight_transformer')
WINDOW = 4
CHANNELS = 7


class Predictor(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == 'weight_mlp':
            self.net = nn.Sequential(nn.Flatten(1),nn.Linear(WINDOW*CHANNELS,8),nn.Tanh())
        elif kind == 'weight_gru':
            self.net = nn.GRU(CHANNELS,8,batch_first=True)
        else:
            self.embed = nn.Linear(CHANNELS,8)
            self.position = nn.Parameter(torch.randn(WINDOW,8)*.02)
            self.net = nn.TransformerEncoderLayer(8,1,16,dropout=0.,batch_first=True)
        self.out = nn.Linear(8,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x):
        if self.kind=='weight_mlp':
            z=self.net(x)
        elif self.kind=='weight_gru':
            z=self.net(x)[0][:,-1]
        else:
            z=self.net(self.embed(x)+self.position,src_key_padding_mask=x[:,:,3]==0)[:,-1]
        return self.out(z).squeeze(-1)


class CoordinateExperts:
    def __init__(self, objective, sizes, seed):
        self.objective = objective
        self.sizes = sizes
        self.models = nn.ModuleList(Predictor(name) for name in NAMES)
        self.opt = torch.optim.Adam(self.models.parameters(),lr=.001)
        self.rng = torch.Generator().manual_seed(seed+1783)
        self.pending = None
        self.metrics = ''

    def scales(self,g,h):
        norm = g.norm().clamp_min(1e-12)
        floor = (norm/math.sqrt(g.numel())*1e-4).clamp_min(1e-12)
        scales = torch.cat([part.square().mean().sqrt().clamp_min(floor).expand_as(part)
                            for part in g.split(self.sizes)])
        return scales,(scales*h/norm).clamp_min(1e-12)

    def inputs(self,state,ids,scales,proposal):
        gs,ds = scales[0][ids],scales[1][ids]
        g = state.gradient[ids]
        x = g.new_zeros(len(g),WINDOW,CHANNELS)
        past = g
        for j in range(WINDOW):
            t = WINDOW-1-j
            x[:,t,0] = (past/gs).asinh()
            x[:,t,3] = 1.
            if j>=len(state.records):
                break
            move,rise = state.records[-1-j]
            change = rise[ids]
            x[:,t,1] = (move[ids]/ds).asinh()
            x[:,t,2] = (change/gs).asinh()
            past = past-change
        if proposal is not None:
            move,relative_length,cos = proposal
            x[:,-1,4] = (move[ids]/ds).asinh()
            x[:,-1,5] = relative_length
            x[:,-1,6] = cos
        return x

    @staticmethod
    def condition(move,g,h):
        norm=move.norm().clamp_min(1e-12)
        return move,math.log1p(norm.item()/h),(-move.dot(g)/(norm*g.norm().clamp_min(1e-12))).item()

    @torch.no_grad()
    def propose(self,index,state,h):
        g=state.gradient
        gs,ds=self.scales(g,h)
        downhill=-g/g.norm().clamp_min(1e-12)
        proposal=self.condition(.5*h*downhill,g,h) if self.objective=='gradient' else None
        parts=[]
        for start in range(0,len(g),4096):
            ids=slice(start,start+4096)
            x=self.inputs(state,ids,(gs,ds),proposal)
            parts.append(self.models[index](x))
        residual=torch.cat(parts)
        if self.objective=='gradient':
            forecast=g+gs*residual
            return -h*forecast/forecast.norm().clamp_min(1e-12)
        return h*downhill+ds*residual

    def record(self,state,move,h):
        g=state.gradient
        ids=torch.randperm(len(g),generator=self.rng)[:512]
        gs,ds=self.scales(g,h)
        proposal=self.condition(move,g,h) if self.objective=='gradient' else None
        x=self.inputs(state,ids,(gs,ds),proposal)
        if self.objective=='gradient':
            self.pending=(x,ids,g[ids],gs[ids])
        else:
            base=-g[ids]*(h/g.norm().clamp_min(1e-12))
            self.fit(x,base,ds[ids],move[ids])

    def observe(self,gradient):
        self.metrics=''
        if self.pending is not None:
            x,ids,base,scale=self.pending
            self.pending=None
            self.fit(x,base,scale,gradient[ids])

    def fit(self,x,base,scale,target):
        # Each expert sees the same coordinates and target, regardless of who won.
        y=(target-base)/scale
        losses=[]
        log=[]
        for name,model in zip(NAMES,self.models):
            residual=model(x)
            losses.append(F.smooth_l1_loss(residual,y))
            pred=base+scale*residual.detach()
            log.append(f'{name}_cos={F.cosine_similarity(pred,target,dim=0).item():.5f}')
            log.append(f'{name}_huber={losses[-1].item():.5g}')
        self.opt.zero_grad()
        torch.stack(losses).sum().backward()
        self.opt.step()
        self.metrics=' '.join([*log,f'weight_base_cos={F.cosine_similarity(base,target,dim=0).item():.5f}',
                               f'weight_base_huber={F.smooth_l1_loss(torch.zeros_like(y),y).item():.5g}'])
