"""Three-action finite-horizon search with counterfactual first-move supervision."""
import math
import torch

from adams_search import unit
from order_mixture import ORDERS
from adams_rollout import coefficients
from path_alpha import PowerLawSolver


class DualAdams(PowerLawSolver):
    def __init__(self, mode, seed):
        super().__init__('path', False, history_length=32)
        if mode not in ('fixed','value','direction','both'):
            raise ValueError('unknown learning mode')
        self.alpha.fill_(.25)
        self.mode = mode
        self.rng = torch.Generator().manual_seed(seed+831)
        self.direction_logits = torch.nn.Parameter(torch.zeros(2,4))
        self.value_logits = torch.nn.Parameter(torch.zeros(8))
        self.direction_fit = torch.optim.Adam([self.direction_logits], lr=.03)
        self.value_fit = torch.optim.Adam([self.value_logits], lr=.03)
        self.last = None
        self.metrics()

    def metrics(self):
        n = getattr(self,'probes',0)
        result = dict(probes=n, probe_regret=getattr(self,'regret',0.)/max(n,1),
                      mean_root_spread=getattr(self,'spread',0.)/max(n,1))
        for key,weights in [('dir',self.direction_logits.softmax(1)),
                            ('val',self.value_logits.softmax(0).reshape(2,4))]:
            for bank,row in zip(('real','aug'),weights.detach().tolist()):
                result.update({f'{key}_{bank}_{q:g}':v for q,v in zip(ORDERS,row)})
        self.probes = 0
        self.regret = self.spread = 0.
        return result

    def fit_probe(self, root_experts, root_directions, costs, features, labels):
        # Rows of costs are root actions, columns are matched random suffixes.
        # Equal costs have zero weight; a clear winner gets more influence.
        with torch.no_grad():
            root_cost = costs.mean(1)
            advantages = root_cost.max()-root_cost
            target = advantages @ root_directions
            self.spread += advantages.max().item()
        if self.mode in ('direction','both') and target.norm().item()>1e-12:
            # All operands except the two mixtures are stopped search-time data.
            proposed = unit((self.direction_logits.softmax(1)[:,:,None]*root_experts).sum(1))
            alignment = -(proposed @ target).mean()
            self.direction_fit.zero_grad()
            alignment.backward()
            self.direction_fit.step()
        if self.mode in ('value','both'):
            # Compare losses on a common minibatch, holding all paths fixed.
            delta = features-features.mean(0)
            error = delta @ self.value_logits.softmax(0)-(labels-labels.mean())
            self.value_fit.zero_grad()
            error.square().mean().backward()
            self.value_fit.step()

    @torch.no_grad()
    def search(self, grad, loss, score=None):
        if self.last is not None:
            old, move = self.last
            length = move.norm()
            if length.item()>1e-12:
                self.history.insert(0,(move,grad-old))
                self.lengths.insert(0,length)
                del self.history[32:],self.lengths[32:]
        downhill = -unit(grad)
        lengths = grad.new_tensor([x.item() for x in self.lengths])
        real_nodes = -lengths.double().cumsum(0).flip([0])
        real_count = len(lengths)
        if real_count:
            moves,rises = (torch.stack(v) for v in zip(*self.history))
            real_rates = (rises/lengths[:,None]).flip([0])
        else:
            real_rates = grad.new_empty((0,grad.numel()))

        def response(dirs, sim_dirs=None, sim_rates=None):
            # Fit a vector secant response along each candidate direction.
            # Synthetic observations are private to a branch; the real bank
            # never incorporates them. Normalize weights jointly with the ridge.
            age = lengths.cumsum(0)
            count = 0 if sim_dirs is None else sim_dirs.shape[1]
            if count:
                age = age + count*h
            w = age.clamp_min(1e-12).pow(-.25)
            numerator = 0.
            denominator = 0.
            if real_count:
                d = dirs @ moves.T
                numerator = (d*w) @ rises
                denominator = (d.square()*w).sum(-1,keepdim=True)
            mass = w.sum()
            if count:
                sw = (torch.arange(count,0,-1,device=grad.device)*h).pow(-.25)
                sd = (sim_dirs*dirs[:,None]).sum(-1)*h
                numerator = numerator + ((sd*sw)[:,:,None]*sim_rates).sum(1)*h
                denominator = denominator + (sd.square()*sw).sum(-1,keepdim=True)
                mass = mass + sw.sum()
            ridge = .0001*mass.clamp_min(1e-12)
            return (numerator+10*ridge*dirs)/(denominator+ridge)

        budget = (self.factor*grad.norm()/downhill.dot(response(downhill[None])[0]).clamp_min(self.floor)).item()
        if not math.isfinite(budget):
            raise FloatingPointError('nonfinite dual-Adams budget')
        if budget<1e-12:
            self.last = None
            return torch.zeros_like(grad)
        h = budget/3
        x = torch.zeros_like(grad)[None]
        simulated_dirs = grad.new_empty((1,0,grad.numel()))
        simulated_rates = simulated_dirs
        gradients = grad.expand(1,2,4,-1)
        values = grad.new_zeros(1,2,4)
        mix = self.direction_logits.detach().softmax(1)
        for level in range(3):
            # The real-only expert extrapolates from the measured root over
            # total distance. The augmented expert reanchors at the branch node.
            root_nodes = torch.cat((real_nodes,real_nodes.new_zeros(1)))
            branch_nodes = torch.cat((real_nodes,torch.arange(level+1,dtype=torch.float64)*h))
            def prepare(delta):
                tables = []
                for nodes,end in ((root_nodes,level*h+delta),(branch_nodes,level*h+delta)):
                    w = torch.stack([coefficients(nodes,end,q,False)[:-1] for q in ORDERS]).to(grad)
                    tables.append((w[:,:real_count] @ real_rates,w[:,real_count:-1],w[:,-1]))
                return tables

            def predict(dirs, parent, tables):
                ds,rs = simulated_dirs[parent],simulated_rates[parent]
                output = []
                for bank,(past,synthetic,current) in enumerate(tables):
                    direction = dirs[:,bank] if dirs.ndim==3 else dirs
                    local = response(direction) if bank==0 else response(direction,ds,rs)
                    base = grad if bank==0 else gradients[parent,1]
                    forecast = base + past + current[:,None]*local[:,None,:]
                    if bank==1 and level:
                        forecast = forecast + synthetic @ rs
                    output.append(forecast)
                return torch.stack(output,dim=1)

            parent = torch.arange(len(x))
            # Propose a finite-segment direction, even at the root: orders can
            # disagree there although all have the same measured starting grad.
            local_down = -unit((gradients*mix[None,:,:,None]).sum(2))
            half = predict(local_down,parent,prepare(h/2))
            full_tables = prepare(h)
            full = predict(local_down,parent,full_tables)
            # For the augmented proposal, actually visit the virtual midpoint.
            # At the root this distinguishes it from a real-history-only forecast.
            mid_direction = -unit((half[:,1]*mix[1,:,None]).sum(1))
            mid_rate = ((half[:,1]-gradients[:,1])*mix[1,:,None]).sum(1)/(h/2)
            trial_nodes = torch.cat((branch_nodes,branch_nodes.new_tensor([(level+.5)*h])))
            trial_w = torch.stack([coefficients(trial_nodes,(level+1)*h,q,False)[:-1]
                                   for q in ORDERS]).to(grad)
            trial_field = response(mid_direction,simulated_dirs,simulated_rates)
            augmented = (half[:,1] + trial_w[:,:real_count]@real_rates
                         + trial_w[:,-2,None]*mid_rate[:,None]
                         + trial_w[:,-1,None]*trial_field[:,None])
            if level:
                augmented += trial_w[:,real_count:-2]@simulated_rates
            experts = -unit(torch.stack((full[:,0],augmented),dim=1))
            proposals = unit((experts*mix[None,:,:,None]).sum(2))
            directions = torch.cat((downhill.expand(len(x),1,-1),proposals),dim=1).flatten(0,1)
            if level==0:
                root_experts,root_directions = experts[0],directions
            parent = parent.repeat_interleave(3)
            future = predict(directions,parent,full_tables)
            values = values[parent]+(.5*h*(gradients[parent]+future)*directions[:,None,None]).sum(-1)
            rise = ((future[:,1]-gradients[parent,1])*mix[1,:,None]).sum(1)/h
            simulated_dirs = torch.cat((simulated_dirs[parent],directions[:,None]),dim=1)
            simulated_rates = torch.cat((simulated_rates[parent],rise[:,None]),dim=1)
            x = x[parent]+h*directions
            gradients = future
        features = values.reshape(27,8)
        predictions = features @ self.value_logits.detach().softmax(0)
        if not torch.isfinite(predictions).all():
            raise FloatingPointError('nonfinite dual-Adams forecasts')
        best = predictions.argmin().item()
        if score is not None:
            # Uniformly sample two distinct depth-two suffixes without replacement.
            # Each suffix is tested after EVERY root action, independent of policy.
            suffix = torch.randperm(9,generator=self.rng)[:2]
            matched = (torch.arange(3)[:,None]*9+suffix).flatten().tolist()
            ids = list(dict.fromkeys([*matched,best]))
            labels = score(x[ids])
            if not torch.isfinite(labels).all():
                raise FloatingPointError('nonfinite dual-Adams probe loss')
            self.regret += (labels[ids.index(best)]-labels.min()).item()
            self.probes += 1
            with torch.enable_grad():
                self.fit_probe(root_experts,root_directions,labels[:6].reshape(3,2),
                               features[ids],labels)
        # Keep decisions prequential: real labels affect future steps only.
        move = x[best].clone()
        self.last = grad,move
        return move
