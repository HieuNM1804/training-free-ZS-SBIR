"""Diagnostic envelope for ALL ratios, not a grid of candidate retrieval settings."""
from pair_language import *
from fp_maximum_bound import curve_bound,shared
from proposal_bounds import prefix,small
from error_triad import tags

GRID=np.r_[0.,2.**(-np.arange(63,-1,-1)/4)]


def score(f,Q,v,h,B,T):
    p=post(B.double(),T)
    out=[]
    for z in Q.split(256):
        q=post(z.double(),T)
        idx=q.argsort(dim=1,descending=True,stable=True)[:,:32]
        head=t.zeros_like(q).scatter_(1,idx,q.gather(1,idx))
        total=q@p.T
        a=head@p.T
        b=(q-head)@p.T
        assert ((a+b-total).abs()/total).max()<1.e-11
        out.append((total,a,b))
    s,H,R=[t.cat(g) for g in zip(*out)]
    return dict(fp=f@h.T,p376=s,head=H,tail=R)


def upper(j,H,R,pi,L,Y):
    # Outward slack includes independently accumulated P376 in the last cell on either side.
    # For each query a higher AP requires earlier cumulative hits at some prefix.
    parts=[]
    for i in range(0,len(Y),256):
        sl=slice(i,i+256)
        a=H[sl][:,pi]
        b=R[sl][:,pi]
        truth=Y[sl,None]==L[None]
        bounds=[]
        for x,y in [(a,b),(b,a)]:
            lo=x
            for h in GRID[1:]:
                hi=x+h*y
                assert (hi>=lo).all()
                bounds.append(curve_bound(truth,L,lo*(1.-1.e-11),hi*(1.+1.e-11),j))
                lo=hi
        parts.append(t.stack(bounds,1).cpu().numpy())
        if i%4096==0 or i+256>=len(Y):print(j,'bound',min(i+256,len(Y)),flush=True)
    return np.concatenate(parts)


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    prior=earlier(j,sha,'write_covariance')
    T=T.double()
    s=score(f,Q,None,h,B,T)
    ck=shots(j,m,score,s,T)
    names,L,Y,pi=labels(j)
    rows,ranks,metrics,maps,l,y=grade(j,s)
    assert t.equal(L,l) and t.equal(Y,y)
    for k in ('fp','p376'):
        assert abs(np.subtract(metrics[k],prior['metrics'][k])).max()<1.e-6
    lim=upper(j,s['head'],s['tail'],pi,L,Y)
    s.clear()
    for k,i in [('head',0),('tail',64),('p376',63),('p376',127)]:
        assert (lim[:,i]+1.e-7>=maps[k][:,0]).all()
    base=maps['p376'][:,0]
    cl=Y.cpu().numpy()
    bound=lim.max(1)
    exact=np.maximum.reduce([base,maps['head'][:,0],maps['tail'][:,0]])
    ids,sha['evaluation_names']=tags(names,T.device)
    word=ids[Y]
    index=t.cat([((x.double()@T.T).argsort(1,descending=True))[:,:32] for x in Q.split(512)])
    missing=((word>=0)&(index!=word[:,None]).all(1)).cpu().numpy()
    c=dict(common=shared(lim,cl,base),per_sketch=interval(bound-base,cl),
           three_row_oracle=interval(exact-base,cl),name_after32=int(missing.sum()),
           after32_contribution=interval((bound-base)*missing,cl))
    print(j,'upper',c,flush=True)
    delta={k:deltas(x-maps['p376'],cl) for k,x in maps.items() if k!='p376'}
    record('tail_weight_limit',j,sha,ck,metrics,rows,ranks,L,Y,start,vs_p376=delta,
           grid=GRID.tolist(),upper_delta=c,mean_by_interval=lim.mean(0).tolist(),
           exhaustive=small(),bootstrap_by_class=10000)


if __name__=='__main__':main(run)
