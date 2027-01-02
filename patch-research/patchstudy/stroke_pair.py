"""Two names matched without viewing any photograph or class label."""
from direct_core import t,np,post

VOTES=('test','q','delta','z','fp_word','mean','std','erase','rotation','centered')
K=16


def candidates(q,z):
    order=q.argsort(dim=1,descending=True,stable=True)
    rank=t.empty_like(order).scatter_(1,order,t.arange(1,len(order[0])+1,device=q.device).expand_as(order))
    inc=((z-q)*.5).clamp_min(0).masked_fill(rank<=K,0.)
    ids=inc.argsort(dim=1,descending=True,stable=True)[:,:64]
    a=q.gather(1,ids)
    d=inc.gather(1,ids)
    r=rank.gather(1,ids)
    # i is the less boosted token, then j indexes larger boosts from largest to least.
    i,j=t.tril_indices(64,64,-1,device=q.device)
    def ratio(x):
        return t.maximum(x[:,i],x[:,j])/t.minimum(x[:,i],x[:,j]).clamp_min(1e-60)
    allow=(d[:,i]>0)&(ratio(a)<=1.5)&(ratio(d)<=1.5)&(ratio(r.double())<=2.)
    ok=allow.any(1)
    first=allow.to(t.uint8).argmax(1)
    pair=ids.gather(1,t.stack([i[first],j[first]],1))
    # Canonical word order for a neutral side comparison.
    pair=pair.sort(1).values
    x=inc.gather(1,pair)*ok[:,None]
    cq=q.gather(1,pair)
    rk=rank.gather(1,pair).double()
    ratio3=t.stack([s.max(1).values/s.min(1).values.clamp_min(1.e-60) for s in (cq,x,rk)],1)
    strict=(ratio3<=1.2).all(1)&ok
    return pair,ok,strict,x,cq,ratio3


def decide(q,z,fp,base,removed,active,T,rot):
    idx,ok,strict,inc,cq,ratios=candidates(q,z)
    text=T[idx]
    def agg(x):
        val=x.masked_fill(~active[:,:,None],-t.inf).amax(1)
        return t.where(active.any(1)[:,None],val,0.)
    changes=90*(base[:,None].double()-removed.double())
    drops=changes@text.transpose(1,2)
    assert (drops[~active]==0).all()
    denom=active.sum(1,keepdim=True).double().clamp_min(1)
    avg=drops.sum(1)/denom
    std=(drops.square().sum(1)/denom-avg.square()).clamp_min(0).sqrt()
    top=agg(drops)
    rand=agg(changes@(text@rot).transpose(1,2))
    u=t.stack([top,cq,inc,z.gather(1,idx),(fp.double()[:,None]*text).sum(2),
               avg,std,agg(-drops),rand,top-avg],2)
    pref=(u[:,0]-u[:,1]).sign()*ok[:,None]
    both=(q+z)*.5
    root=both.scatter_add(1,idx,-inc)
    add=inc.min(1,keepdim=True).values
    assert (root>=0).all()
    return dict(idx=idx,ok=ok,strict=strict,inc=inc,cq=cq,ratios=ratios,vote=pref,root=root,add=add)


def score(d,p):
    raw=d['root']@p.T
    a,b=p.T[d['idx']].unbind(1)
    left=raw+d['add']*a
    right=raw+d['add']*b
    v=d['vote'][:,:1]
    # Use a deterministic left tie for a complete ranking, and award half a vote in diagnostics.
    return left,right,t.where(v>=0,left,right)
