"""Convex relative-entropy certificate; no learned model parameters."""
import torch

@torch.inference_mode()
def solve(responses,constant,log_prior):
    r=responses.double();c=constant.double();log_a=log_prior.double().expand_as(r)
    log_a=log_a-log_a.logsumexp(-1,keepdim=True)
    native=c+(log_a.exp()*r).sum((-1,-2));maximum=c+r.max(-1).values.sum(-1)
    zero=native>=0;feasible=maximum>1e-10;active=~zero&feasible
    cost=torch.full_like(c,torch.inf);cost[zero]=0.;dual=torch.zeros_like(c)
    residual=torch.zeros_like(c);gap=torch.zeros_like(c);normalization=torch.zeros_like(c)
    if active.any():
        rr=r[active];cc=c[active];aa=log_a[active]
        def tilted(lam):
            z=aa+lam[:,None,None]*rr;lp=z-z.logsumexp(-1,keepdim=True)
            return lp,cc+(lp.exp()*rr).sum((-1,-2))
        low=torch.zeros_like(cc);high=torch.ones_like(cc)
        for _ in range(64):
            _,f=tilted(high);need=f<0
            if not need.any():break
            high=torch.where(need,2*high,high)
        assert not need.any(),'Unbracketed finite optimum'
        for _ in range(60):
            mid=(low+high)/2;_,f=tilted(mid)
            low=torch.where(f<0,mid,low);high=torch.where(f>=0,mid,high)
        lam=high;lp,f=tilted(lam);p=lp.exp()
        primal=(p*(lp-aa)).sum((-1,-2))
        bound=-lam*cc-(aa+lam[:,None,None]*rr).logsumexp(-1).sum(-1)
        variance=((p*rr.square()).sum(-1)-(p*rr).sum(-1).square()).sum(-1)
        assert (variance>=-1e-12).all()
        assert (f>=-1e-10).all() and f.abs().max()<1e-8
        assert (primal-bound).abs().max()<1e-8 and (primal>=-1e-10).all()
        cost[active]=primal;dual[active]=lam;residual[active]=f;gap[active]=primal-bound
        normalization[active]=(p.sum(-1)-1).abs().max(-1).values
    return dict(cost=cost,dual=dual,initial=native,maximum=maximum,feasible=feasible|zero,
        zero=zero,active=active,residual=residual,gap=gap,normalization=normalization)
