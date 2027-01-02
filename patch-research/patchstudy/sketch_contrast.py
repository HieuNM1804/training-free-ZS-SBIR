"""Subtract evidence available in a random FP patch, using one visual pass."""
from pair_language import *

KEYS=('p376','contrast','sharp','shuffle','fp_control','order')


def readout(f,Q,v,T):
    x=(90*Q.double())@T.T
    y=(90*f.double())@T.T
    r=((90*v.double())@T.T).softmax(2).mean(1).log()
    pi=t.randperm(len(T),generator=t.Generator().manual_seed(42)).to(T.device)
    q=x.softmax(1)
    z=2*x-r
    idx=z.argsort(dim=1,descending=True,stable=True)
    order=t.empty_like(q).scatter_(1,idx,q.sort(dim=1,descending=True).values)
    return dict(p376=q,contrast=z.softmax(1),sharp=(2*x).softmax(1),
                shuffle=(2*x-r[:,pi]).softmax(1),fp_control=(2*x-y).softmax(1),order=order)


def score(f,Q,v,h,B,T):
    p=post(B.double(),T)
    return dict(fp=f@h.T,**{k:a@p.T for k,a in readout(f,Q,v,T).items()})


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    frozen=sha.copy()
    old=earlier(j,sha,'error_triad')
    assert all(old['inputs'][k]==v for k,v in frozen.items())
    V=V[:,1:].contiguous().cuda()
    T=T.double()
    p=post(B.double(),T)
    s={k:t.empty((len(f),len(h)),device=f.device,dtype=t.double) for k in KEYS}
    for i in range(0,len(f),64):
        ix=slice(i,i+64)
        q=readout(f[ix],Q[ix],V[ix],T)
        for k,a in q.items():
            s[k][ix]=a@p.T
        if i%4096==0:
            t.cuda.synchronize()
            print(j,i,round(time.monotonic()-start,1),flush=True)
    s=dict(fp=f@h.T,**s)
    assert all(t.isfinite(v).all() for v in s.values())
    del p,V
    ck=shots(j,m,score,s,T)
    summarize('sketch_contrast',j,sha,ck,old,s,'contrast',start)


if __name__=='__main__':main(run)
