"""Bounded CPU beam search with batched fractional Adams–Moulton expansions."""
import math
import torch
from torch.func import functional_call, vmap
from adams_rollout import coefficients
from path_alpha import PowerLawSolver


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def leaf_losses(model, moves, inputs, labels):
    """Parallel independent forwards, with private BatchNorm buffers per leaf."""
    params = {}
    offset = 0
    for name,p in model.named_parameters():
        size = p.numel()
        params[name] = p + moves[:,offset:offset+size].reshape(-1,*p.shape)
        offset += size
    buffers = {k:v.expand(len(moves),*v.shape).clone() for k,v in model.named_buffers()}
    def score(p,b):
        logits = functional_call(model,(p,b),(inputs,))
        return torch.nn.functional.cross_entropy(logits, labels)
    return vmap(score)(params,buffers)


class AdamsSearch(PowerLawSolver):
    def __init__(self, width, depth, order):
        super().__init__('path',False,history_length=32)
        if min(width,depth)<1 or not .05<=order<=1:
            raise ValueError('invalid search configuration')
        self.alpha.fill_(.25)
        self.width,self.depth,self.order=width,depth,order
        self.last=None
        self.rates=[]
        self.clear()

    def clear(self):
        self.probes=self.overrides=self.forwards=self.expanded=self.calls=0
        self.regret=self.gain=0.

    def metrics(self):
        n=max(1,self.probes)
        row=dict(probes=self.probes,probe_forwards=self.forwards,overrides=self.overrides,
                 mean_probe_regret=self.regret/n,mean_gain_vs_straight=self.gain/n,
                 mean_nodes=self.expanded/max(1,self.calls))
        self.clear()
        return row

    @torch.no_grad()
    def search(self,g,loss,score=None):
        if self.last is not None:
            prev,move,rate=self.last
            length=move.norm()
            if length.item()>1e-12:
                self.history.insert(0,(move,g-prev))
                self.lengths.insert(0,length)
                self.rates.append(rate)
                del self.history[32:],self.lengths[32:],self.rates[:-32]
        if self.history:
            moves,rises=(torch.stack(v) for v in zip(*self.history))
            weights=self.history_weights(len(moves))
        def field(u):
            if not self.history:
                return 10*u
            proj=u@moves.T
            c=proj*weights
            return (c@rises+.001*u)/((proj*c).sum(-1,keepdim=True)+.0001)
        downhill=-unit(g)
        tangent=unit(self.last[1]) if self.last is not None and self.last[1].norm()>0 else downhill
        f0=field(downhill)
        budget=(self.factor*g.norm()/downhill.dot(f0).clamp_min(self.floor)).item()
        if budget<=1e-12:
            self.last=None
            return torch.zeros_like(g)
        if not math.isfinite(budget):
            raise FloatingPointError('nonfinite search budget')
        self.calls+=1
        ages=torch.tensor([v.item() for v in self.lengths],dtype=torch.float64).cumsum(0)
        history_nodes=-ages.flip([0])
        # Each depth has the same arc increment. Stopping at intermediate depths
        # chooses a shorter distance; stopping at the root chooses zero.
        h=budget/self.depth
        x=torch.zeros_like(g)[None]
        gradients=g[None]
        values=g.new_tensor([loss])
        past=g.new_empty((1,0,g.numel()))
        real=torch.stack(self.rates) if self.rates else g.new_empty((0,g.numel()))
        # Explicit straight control scored by the same fractional left rule.
        def weights_at(k,ds,linear):
            nodes=torch.cat((history_nodes,torch.arange(k+1,dtype=torch.float64)*ds))
            return coefficients(nodes,(k+1)*ds,self.order,linear).to(g.dtype)
        sw=weights_at(0,budget,False)
        straight_g=g+sw[:len(real)]@real+sw[-2]*f0
        leaves=[torch.stack((torch.zeros_like(g),budget*downhill))]
        scores=[g.new_tensor([loss,loss+.5*budget*downhill.dot(g+straight_g).item()])]
        first_rates=[torch.stack((f0,f0))]
        root_rates=None
        for k in range(self.depth):
            # Three policies: local downhill, halfway toward previous motion,
            # and retain the initial downhill direction. Deduplicate root aliases.
            dirs=[-unit(gradients),unit(-unit(gradients)+tangent)]
            if k: dirs.append(downhill.expand_as(gradients))
            elif torch.allclose(dirs[0],dirs[1]): dirs.pop()
            count=len(dirs)
            u=torch.stack(dirs,1).flatten(0,1)
            parent=torch.arange(len(x)).repeat_interleave(count)
            pg=gradients[parent]
            f=field(u)
            wp=weights_at(k,h,False)
            wc=weights_at(k,h,True)
            def forecast(w):
                old=w[:len(real)]@real
                synthetic=w[len(real):-2]@past if k else 0.
                if k: synthetic=synthetic[parent]
                return pg+old+synthetic+w[-2]*f
            gp=forecast(wp)
            up=-unit(gp)
            # Apply the same branch policy to the predicted endpoint gradient.
            actions=torch.arange(count).repeat(len(x))
            up=torch.where((actions==1)[:,None],unit(up+tangent),up)
            up=torch.where((actions==2)[:,None],downhill,up)
            gc=forecast(wc)+wc[-1]*field(up)
            end=x[parent]+.5*h*(u+up)
            val=values[parent]+.5*h*((pg*u).sum(-1)+(gp*up).sum(-1))
            if not torch.isfinite(val).all(): raise FloatingPointError('nonfinite branch loss')
            idx=val.argsort()[:self.width]
            self.expanded+=len(val)
            root_rates=f[idx] if k==0 else root_rates[parent[idx]]
            x,gradients,values=end[idx],gc[idx],val[idx]
            past=torch.cat((past[parent[idx]],f[idx,None]),dim=1)
            leaves.append(x)
            scores.append(values)
            first_rates.append(root_rates)
        endpoints=torch.cat(leaves)
        predictions=torch.cat(scores)
        rates=torch.cat(first_rates)
        cheap=predictions.argmin().item()
        chosen=cheap
        if score is not None:
            # Always include no move and the scalar straight step.
            finalists=list(dict.fromkeys((0,1,cheap)))
            for j in predictions.argsort().tolist():
                if j not in finalists and len(finalists)<self.width+2:
                    finalists.append(j)
            observed=score(endpoints[finalists])
            if not torch.isfinite(observed).all(): raise FloatingPointError('nonfinite probe loss')
            best=observed.argmin().item()
            chosen=finalists[best]
            self.probes+=1
            self.forwards+=len(finalists)
            self.overrides+=int(chosen!=cheap)
            self.regret+=(observed[finalists.index(cheap)]-observed[best]).item()
            self.gain+=(observed[1]-observed[best]).item()
        move=endpoints[chosen].clone()
        self.last=g,move,rates[chosen].clone()
        return move
