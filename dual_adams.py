"""Three-action finite-horizon search with counterfactual first-move supervision."""
import math
import torch

from adams_search import unit
from order_mixture import ORDERS
from adams_rollout import coefficients
from path_alpha import PowerLawSolver


class DualAdams(PowerLawSolver):
    def __init__(self, mode, seed, execution="leaf"):
        super().__init__('path', False, history_length=32)
        if mode not in ('fixed','value','direction','both'):
            raise ValueError('unknown learning mode')
        self.alpha.fill_(.25)
        if execution not in ('leaf','first','reuse'):
            raise ValueError('unknown tree execution mode')
        self.execution = execution
        self.tree = []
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
        calls = max(1,getattr(self,'calls',0))
        result.update(mean_replayed_edges=getattr(self,'replayed',0)/calls,
                      retained_first_fraction=getattr(self,'retained',0)/calls,
                      mean_fresh_edge_length=getattr(self,'fresh_length',0.)/calls,
                      mean_applied_length=getattr(self,'applied_length',0.)/calls)
        self.calls=self.replayed=self.retained=0
        self.fresh_length=self.applied_length=0.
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

        def response(dirs, sim_dirs=None, sim_rates=None, widths=()):
            # Fit a vector secant response along each candidate direction.
            # Synthetic observations are private to a branch; the real bank
            # never incorporates them. Normalize weights jointly with the ridge.
            age = lengths.cumsum(0)
            count = 0 if sim_dirs is None else sim_dirs.shape[1]
            if count:
                age = age + sum(widths)
            w = age.clamp_min(1e-12).pow(-.25)
            numerator = 0.
            denominator = 0.
            if real_count:
                d = dirs @ moves.T
                numerator = (d*w) @ rises
                denominator = (d.square()*w).sum(-1,keepdim=True)
            mass = w.sum()
            if count:
                sizes = grad.new_tensor(widths)
                sw = sizes.flip([0]).cumsum(0).flip([0]).pow(-.25)
                sd = (sim_dirs*dirs[:,None]).sum(-1)*sizes
                numerator = numerator + ((sd*sw*sizes)[:,:,None]*sim_rates).sum(1)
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
        fresh_h = budget/3
        self.calls += 1
        self.fresh_length += fresh_h
        mix = self.direction_logits.detach().softmax(1)
        leaf_x, leaf_features, first_edges = [], [], []
        fresh_leaves = {}
        root_targets = []
        old_roots = {id(edge) for edge in self.tree}

        # A group shares its distance grid, but not its predicted states. Each
        # tree edge stores its exact displacement and a list of child edges.
        def expand(x, gradients, values, sim_dirs, sim_rates, widths, children,
                   roots, paths):
            level=len(widths)
            elapsed=sum(widths)
            node_times=real_nodes.new_tensor([0.,*widths]).cumsum(0)
            root_nodes=torch.cat((real_nodes,node_times[:1]))
            branch_nodes=torch.cat((real_nodes,node_times))

            def prepare(delta):
                tables=[]
                for nodes in (root_nodes,branch_nodes):
                    w=torch.stack([coefficients(nodes,elapsed+delta,q,False)
                                   for q in ORDERS]).to(grad)
                    tables.append((w[:,:real_count]@real_rates,w[:,real_count:-2],w[:,-2]))
                return tables

            def predict(dirs,parent,tables):
                ds,rs=sim_dirs[parent],sim_rates[parent]
                output=[]
                for bank,(past,synthetic,current) in enumerate(tables):
                    direction=dirs[:,bank] if dirs.ndim==3 else dirs
                    local=response(direction) if bank==0 else response(direction,ds,rs,widths)
                    base=grad if bank==0 else gradients[parent,1]
                    forecast=base+past+current[:,None]*local[:,None,:]
                    if bank==1 and level:
                        forecast=forecast+synthetic@rs
                    output.append(forecast)
                return torch.stack(output,dim=1)

            parents=torch.arange(len(x))
            local_down=-unit((gradients*mix[None,:,:,None]).sum(2))
            half=predict(local_down,parents,prepare(fresh_h/2))
            tables=prepare(fresh_h)
            full=predict(local_down,parents,tables)
            mid_direction=-unit((half[:,1]*mix[1,:,None]).sum(1))
            mid_rate=((half[:,1]-gradients[:,1])*mix[1,:,None]).sum(1)/(fresh_h/2)
            trial_nodes=torch.cat((branch_nodes,node_times.new_tensor([elapsed+fresh_h/2])))
            tw=torch.stack([coefficients(trial_nodes,elapsed+fresh_h,q,False)[:-1]
                            for q in ORDERS]).to(grad)
            trial_field=response(mid_direction,sim_dirs,sim_rates,widths)
            augmented=(half[:,1]+tw[:,:real_count]@real_rates+
                       tw[:,-2,None]*mid_rate[:,None]+tw[:,-1,None]*trial_field[:,None])
            if level:
                augmented+=tw[:,real_count:-2]@sim_rates
            experts=-unit(torch.stack((full[:,0],augmented),dim=1))
            proposals=unit((experts*mix[None,:,:,None]).sum(2))
            dirs=torch.cat((downhill.expand(len(x),1,-1),proposals),dim=1)
            if level==0:
                root_targets.extend((experts[0],dirs[0]))

            groups={}
            for i,edges in enumerate(children):
                # Snapshot before appending new proposals. Retained edges keep
                # their original arc increments even when this batch's h changes.
                for edge in list(edges):
                    groups.setdefault(edge[1],[]).append((i,edge,None))
                    self.replayed+=1
                for action in range(3):
                    edge=(fresh_h*dirs[i,action],fresh_h,[])
                    edges.append(edge)
                    path=None if paths[i] is None else paths[i]+(action,)
                    groups.setdefault(fresh_h,[]).append((i,edge,path))
            for length,records in groups.items():
                parent=torch.tensor([i for i,_,_ in records])
                deltas=torch.stack([edge[0] for _,edge,_ in records])
                direction=deltas/length
                future=predict(direction,parent,tables if length==fresh_h else prepare(length))
                val=values[parent]+(.5*(gradients[parent]+future)*deltas[:,None,None]).sum(-1)
                end=x[parent]+deltas
                root=[edge if level==0 else roots[i] for i,edge,_ in records]
                if level==2:
                    offset=len(first_edges)
                    for j,(_,_,path) in enumerate(records):
                        if path is not None:
                            fresh_leaves[path]=offset+j
                    first_edges.extend(root)
                    leaf_x.append(end)
                    leaf_features.append(val.reshape(-1,8))
                else:
                    rise=((future[:,1]-gradients[parent,1])*mix[1,:,None]).sum(1)/length
                    expand(end,future,val,torch.cat((sim_dirs[parent],direction[:,None]),1),
                           torch.cat((sim_rates[parent],rise[:,None]),1),widths+(length,),
                           [edge[2] for _,edge,_ in records],root,[path for _,_,path in records])

        empty=grad.new_empty((1,0,grad.numel()))
        expand(torch.zeros_like(grad)[None],grad.expand(1,2,4,-1),grad.new_zeros(1,2,4),
               empty,empty,(),[self.tree],[],[()])
        root_experts,root_directions=root_targets
        features=torch.cat(leaf_features)
        x=torch.cat(leaf_x)
        predictions = features @ self.value_logits.detach().softmax(0)
        if not torch.isfinite(predictions).all():
            raise FloatingPointError('nonfinite dual-Adams forecasts')
        best = predictions.argmin().item()
        if score is not None:
            # Uniformly sample two distinct depth-two suffixes without replacement.
            # Each suffix is tested after EVERY root action, independent of policy.
            suffix = torch.randperm(9,generator=self.rng)[:2]
            matched = [fresh_leaves[(a,j//3,j%3)] for a in range(3) for j in suffix.tolist()]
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
        edge=first_edges[best]
        self.retained+=int(id(edge) in old_roots)
        move=x[best].clone() if self.execution=='leaf' else edge[0].clone()
        self.tree=edge[2] if self.execution=='reuse' else []
        self.applied_length+=move.norm().item()
        self.last = grad,move
        return move
