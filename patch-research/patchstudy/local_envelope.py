"""Image-local maximum posterior by token. No gallery-level vocabulary or calibration."""
from pair_language import *

KEYS=('fp','p376','envelope','fp_only','patch_only','max_logit','mean')


def readout(f,Q,v,T):
    q=post(Q.double(),T)
    g=post(f.double(),T)
    z=(90*v.double())@T.T
    p=z.softmax(-1)
    local=p.amax(1)
    raw=((90*Q.double())@T.T).maximum(z.amax(1))
    return dict(p376=q,envelope=q.maximum(local),fp_only=q.maximum(g),patch_only=local,
                max_logit=raw.softmax(-1),mean=(q+p.sum(1))/50)


def score(f,Q,v,h,B,T):
    r=readout(f,Q,v,T)
    p=post(B.double(),T)
    return dict(fp=f@h.T,**{k:z@p.T for k,z in r.items()})


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    frozen=sha.copy()
    old=earlier(j,sha,'error_triad')
    assert all(old['inputs'][k]==v for k,v in frozen.items())
    T=T.double()
    V=V[:,1:].contiguous().cuda()
    p=post(B.double(),T)
    s={k:t.empty((len(f),len(h)),device=f.device,dtype=t.double) for k in KEYS[1:]}
    for i in range(0,len(f),64):
        ix=slice(i,i+64)
        q=readout(f[ix],Q[ix],V[ix],T)
        for k,a in q.items():s[k][ix]=a@p.T
        if i%3072==0:
            t.cuda.synchronize()
            print(j,i,round(time.monotonic()-start,1),flush=True)
    s=dict(fp=f@h.T,**s)
    assert all(t.isfinite(v).all() for v in s.values())
    del p,V
    ck=shots(j,m,score,s,T)
    summarize('local_envelope',j,sha,ck,old,s,'envelope',start)


if __name__=='__main__':main(run)
