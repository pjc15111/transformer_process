"""Online mixture of fixed-order Adams loss forecasts for four prescribed moves."""
import math
import torch
from adams_rollout import coefficients
from path_alpha import PowerLawSolver

ORDERS = (.25, .5, .75, 1.)


class OrderMixture(PowerLawSolver):
    def __init__(self, mode):
        super().__init__('path', False, history_length=32)
        if mode not in ('equal','learned','ordinary'):
            raise ValueError('unknown order mixture')
        self.mode = mode
        self.alpha.fill_(.25)
        self.log_weights = torch.nn.Parameter(torch.zeros(len(ORDERS)))
        self.fit = torch.optim.Adam([self.log_weights], lr=.05)
        self.last = None
        self.rates = []
        self.metrics()

    def weights(self):
        if self.mode == 'ordinary':
            return self.log_weights.new_tensor([0,0,0,1])
        return self.log_weights.detach().softmax(0)

    def metrics(self):
        n = getattr(self,'probes',0)
        row = dict(probes=n, probe_regret=getattr(self,'regret',0.)/max(1,n),
                   equal_regret=getattr(self,'equal_regret',0.)/max(1,n))
        row.update({f'weight_{q:g}':w for q,w in zip(ORDERS,self.weights().tolist())})
        self.probes=0
        self.regret=self.equal_regret=0.
        return row

    def update(self, predictions, observed):
        # Full straight step (row 2) is the common reference.
        features=predictions-predictions[2]
        target=observed-observed[2]
        self.fit.zero_grad()
        error=features @ self.log_weights.softmax(0)-target
        error.square().mean().backward()
        self.fit.step()

    @torch.no_grad()
    def propose(self,g,score):
        if self.last is not None:
            previous, move, old_rate=self.last
            length=move.norm()
            if length.item()>1e-12:
                self.history.insert(0,(move,g-previous))
                self.lengths.insert(0,length)
                self.rates.append(old_rate)
                del self.history[32:], self.lengths[32:], self.rates[:-32]
        if self.history:
            moves,rises=(torch.stack(v) for v in zip(*self.history))
            weights=self.history_weights(len(moves))
        def response(u):
            if not self.history:
                return 10*u
            projected=moves@u
            weighted=weights*projected
            return (rises.T@weighted+.001*u)/(projected.dot(weighted)+.0001)

        u=-g/g.norm().clamp_min(1e-12)
        f=response(u)
        budget=(self.factor*g.norm()/u.dot(f).clamp_min(self.floor)).item()
        if not math.isfinite(budget):
            raise FloatingPointError('nonfinite order-mixture budget')
        if budget <= 1e-12:
            self.last=None
            return torch.zeros_like(g)
        ages=torch.tensor([x.item() for x in self.lengths],dtype=torch.float64).cumsum(0)
        nodes=torch.cat((-ages.flip([0]),ages.new_zeros(1)))
        fields=torch.stack([*self.rates,f])
        endpoints=[]
        forecasts=[]
        for h in (budget/4,budget/2):
            # Two prescribed segments per path. The proposal direction uses q=1
            # throughout: fitting the evaluator cannot change the candidate set here.
            gmid=g+h*f
            turned=-gmid/gmid.norm().clamp_min(1e-12)
            later=torch.cat((nodes,nodes.new_tensor([h])))
            w1=torch.stack([coefficients(nodes,h,q,False)[:-1] for q in ORDERS]).to(g)
            w2=torch.stack([coefficients(later,2*h,q,False)[:-1] for q in ORDERS]).to(g)
            gradients=g+w1@fields
            first_loss=.5*h*((gradients+g)@u)
            for v in (u,turned):
                end_grad=gradients+w2[:,:-1]@fields+w2[:,-1:]*response(v)
                forecasts.append(first_loss+.5*h*((gradients+end_grad)@v))
                endpoints.append(h*(u+v))
        predictions=torch.stack(forecasts)
        chosen=(predictions@self.weights()).argmin().item()
        if score is not None:
            observed=score(torch.stack(endpoints))
            if not torch.isfinite(observed).all():
                raise FloatingPointError('nonfinite probe scores')
            self.probes+=1
            self.regret+=(observed[chosen]-observed.min()).item()
            equal=predictions.mean(dim=1).argmin()
            self.equal_regret+=(observed[equal]-observed.min()).item()
            if self.mode=='learned':
                with torch.enable_grad():
                    self.update(predictions,observed)
        self.last=g,endpoints[chosen],f
        return endpoints[chosen]
