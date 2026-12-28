import torch
import numpy as np

def measure(z,lab,qv,col,gallery,labels,apcut):
    # Post-hoc evaluator. Label-dependent diagnostics never enter the worker.
    q=torch.from_numpy(qv.copy());mass=q.topk(32).values.sum();c=col[lab]
    head=z[2];full=z[1];outside=c>=0 and not (q.topk(32).indices==c).any().item()
    aux=torch.stack([head,full])
    if outside:
        gy=torch.from_numpy(gallery[:,lab]);term=q[c]*gy
        aux=torch.stack([(head*mass+term)/(mass+q[c]),(full-term).clamp_min(0)/(1-q[c])])
    def ap(a):
        v=(labels[a.topk(apcut,sorted=True).indices]==lab).double()
        return ((v.cumsum(1)/torch.arange(1,apcut+1))*v).sum(1)/v.sum(1).clamp_min(1)
    raw=torch.cat([z[1:],aux]);kd=((1+raw)*.5).clamp(torch.finfo(z.dtype).eps,1.)
    return np.r_[int(outside),float(mass),ap(kd).numpy(),ap(raw).numpy()]
