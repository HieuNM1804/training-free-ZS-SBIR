"""Hudson & Smith (3)-(6). Each row of scores is a separate sketch."""
import torch as t

def matrix(idx):
    n,k=idx.shape
    weights=1-t.arange(k,device=idx.device,dtype=t.float32)/(n-1)
    return weights.new_zeros(n,n).scatter_(1,idx,weights.expand(n,-1))

def votes(start,mat,k=256):
    x=start.clone()
    for i in range(10):
        selected=x.topk(k,dim=1).indices
        x.add_(t.zeros_like(x).scatter_(1,selected,1.)@mat,alpha=.5/k)
        if i in (0,9): yield x.clone()

def orient(W,mode):
    if mode=='reverse':return W.T
    if mode=='correct':return W*(W[0].sum()/W.sum(0).clamp_min(1e-6))
    assert mode in ('forward','l2')
    return W
