"""CPU fractional Adams endpoint forecasts on irregular distance intervals."""
import math
import torch
from path_alpha import PowerLawSolver


def quadrature(nodes, end, q, linear):
    """Nodal weights for I^q using constant-left or linear interpolation."""
    left, right = nodes[:-1], nodes[1:]
    a, b = (end-left).clamp_min(0), (end-right).clamp_min(0)
    mass = (a.pow(q)-b.pow(q))/math.gamma(1+q)
    w = torch.zeros_like(nodes)
    w[:-1] = mass
    if linear:
        moment = q*(a.pow(q+1)-b.pow(q+1))/math.gamma(q+2)
        wr = (a*mass-moment)/(right-left)
        w[:-1] -= wr
        w[1:] += wr
    return w


def coefficients(nodes, end, q, linear):
    extended = torch.cat((nodes,nodes.new_tensor([end])))
    w = quadrature(extended,end,q,linear)
    w[:-1] -= quadrature(nodes,nodes[-1],q,linear)
    return w


class AdamsRollout(PowerLawSolver):
    def __init__(self, method, q, learn_q, tolerance):
        super().__init__('path', False, history_length=32)
        if method not in ('ab','abm') or not .05 <= q <= 1 or tolerance <= 0:
            raise ValueError('invalid Adams settings')
        self.alpha.fill_(.25)
        self.method, self.q, self.learn_q, self.tolerance = method,q,learn_q,tolerance
        self.last = None
        self.rates = []
        self.next_h = None
        self.metrics()

    def metrics(self):
        n = max(1,getattr(self,'count',0))
        result = dict(final_q=self.q, gradient_angle_deg=getattr(self,'angles',0)/n,
                      gradient_norm_rmse=(getattr(self,'mag_sq',0)/n)**.5,
                      next_loss_rmse=(getattr(self,'loss_sq',0)/n)**.5,
                      mean_substeps=getattr(self,'stages',0)/max(1,getattr(self,'calls',0)),
                      tolerance_limited_fraction=getattr(self,'limited',0)/max(1,getattr(self,'stages',0)))
        self.count=self.calls=self.stages=self.limited=0
        self.angles=self.mag_sq=self.loss_sq=0.
        return result

    @torch.no_grad()
    def step(self, grad, loss):
        norm = grad.norm()
        if self.last is not None:
            old,move,rate,pred,pred_loss,sensitivity = self.last
            cosine = torch.nn.functional.cosine_similarity(grad,pred,dim=0)
            self.angles += math.degrees(math.acos(cosine.clamp(-1,1).item()))
            self.mag_sq += (pred.norm()-norm).item()**2
            self.loss_sq += (pred_loss-loss)**2
            self.count += 1
            if sensitivity is not None:
                # Online gradient of relative squared forecast error, conditional
                # on the accepted nodes and their field evaluations.
                dq = (pred-grad).dot(sensitivity)/grad.square().sum().clamp_min(1e-8)
                self.q = min(1., max(.05, self.q-.01*dq.clamp(-1,1).item()))
            length=move.norm()
            if length.item()>1e-12:
                self.history.insert(0,(move,grad-old))
                self.lengths.insert(0,length)
                self.rates.append(rate)
                del self.history[32:], self.lengths[32:], self.rates[:-32]

        if self.history:
            moves,rises=(torch.stack(v) for v in zip(*self.history))
            weights=self.history_weights(len(self.history))

        def field(g):
            direction=-g/g.norm().clamp_min(1e-12)
            if not self.history:
                return direction,10*direction
            d=moves@direction
            c=weights*d
            return direction,(rises.T@c+.001*direction)/(d.dot(c)+.0001)

        u,f=field(grad)
        budget=(self.factor*norm/u.dot(f).clamp_min(self.floor)).item()
        if not math.isfinite(budget):
            raise FloatingPointError('nonfinite travel budget')
        min_h=budget/8
        h=min(budget,max(min_h,self.next_h or budget/2))
        ages=torch.tensor([v.item() for v in self.lengths],dtype=torch.float64).cumsum(0)
        nodes=torch.cat((-ages.flip([0]),torch.zeros(1,dtype=torch.float64)))
        fields=torch.stack([*self.rates,f])
        start_rate=f
        x=torch.zeros_like(grad)
        sensitivity=torch.zeros_like(grad) if self.learn_q else None
        g,ell,t=grad,loss,0.
        while t<budget:
            end=min(budget,t+h)
            h=end-t
            wp=coefficients(nodes,end,self.q,False).to(grad.dtype)
            gp=g+wp[:-1]@fields
            up,fp=field(gp)
            wc=coefficients(nodes,end,self.q,True).to(grad.dtype)
            gc=g+wc[:-1]@fields+wc[-1]*fp
            err=((gc-gp).norm()/g.norm().clamp_min(1e-6)).item()
            if not math.isfinite(err):
                raise FloatingPointError('nonfinite Adams forecast')
            scale=min(2.,max(.25,.9*(self.tolerance/max(err,1e-12))**(1/(1+self.q))))
            if err>self.tolerance and h>min_h*(1+1e-8):
                h=max(min_h,h*min(.8,scale))
                continue
            self.limited+=int(err>self.tolerance)
            self.stages+=1
            correct=self.method=='abm'
            if sensitivity is not None:
                lo,hi=max(.05,self.q-.001),min(1.,self.q+.001)
                dw=((coefficients(nodes,end,hi,correct)-coefficients(nodes,end,lo,correct))/(hi-lo)).to(grad.dtype)
                sensitivity+=dw[:-1]@fields+dw[-1]*fp
            if correct:
                x+=.5*h*(u+up)
                ell+=.5*h*(u.dot(g)+up.dot(gp)).item()
                g=gc
            else:
                x+=h*u
                ell+=h*u.dot(g).item()
                g=gp
            h=max(min_h,h*scale)
            t=end
            if t<budget:
                u,f=field(g)
                nodes=torch.cat((nodes,nodes.new_tensor([t])))
                fields=torch.cat((fields,f.unsqueeze(0)))
        self.next_h=h
        self.calls+=1
        self.last=grad,x,start_rate,g,ell,sensitivity
        return x
