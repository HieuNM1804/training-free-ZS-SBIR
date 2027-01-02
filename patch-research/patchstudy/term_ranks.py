"""Change only the word order within the distribution of a single sketch."""
from pair_language import *

KEYS=('p376','product','fp_rank','shuffle','logit','tail')


def order(x):
    ix=x.argsort(dim=1,descending=True,stable=True)
    r=t.empty_like(ix)
    r.scatter_(1,ix,t.arange(1,x.shape[1]+1,device=x.device).expand_as(ix))
    return ix,r


def readout(f,Q,T):
    x=(90*Q.double())@T.T
    y=(90*f.double())@T.T
    iq,rq=order(x)
    ig,rg=order(y)
    q=x.softmax(1)
    mass=q.gather(1,iq)
    def assign(ix):
        return t.empty_like(mass).scatter_(1,ix,mass)
    def by(index):
        return index.argsort(dim=1,stable=True)
    pi=t.randperm(x.shape[-1],generator=t.Generator().manual_seed(42)).to(x.device)
    prod=rq*rg
    # Product under 2^31, stable ties by word ID also inside the tail.
    tail=iq.clone()
    ids=iq[:,32:512].sort(1).values
    tail[:,32:512]=ids.gather(1,by(prod.gather(1,ids)))
    return dict(p376=q,product=assign(by(prod)),fp_rank=assign(ig),
                shuffle=assign(by(rq*rg[:,pi])),logit=assign(by(-x-y)),tail=assign(tail))


def score(f,Q,v,h,B,T):
    p=post(B.double(),T)
    return dict(fp=f@h.T,**{k:a@p.T for k,a in readout(f,Q,T).items()})


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    frozen=sha.copy()
    old=earlier(j,sha,'error_triad')
    assert all(old['inputs'][k]==v for k,v in frozen.items())
    T=T.double()
    p=post(B.double(),T)
    s={k:t.empty((len(f),len(h)),device=f.device,dtype=t.double) for k in KEYS}
    for i in range(0,len(f),256):
        ix=slice(i,i+256)
        q=readout(f[ix],Q[ix],T)
        for k,a in q.items():
            s[k][ix]=a@p.T
        if i%4096==0:
            t.cuda.synchronize()
            print(j,i,round(time.monotonic()-start,1),flush=True)
    s=dict(fp=f@h.T,**s)
    assert all(t.isfinite(v).all() for v in s.values())
    del p,V
    ck=shots(j,m,score,s,T)
    summarize('term_ranks',j,sha,ck,old,s,'product',start)


if __name__=='__main__':main(run)
