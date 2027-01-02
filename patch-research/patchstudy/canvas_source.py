"""Projecting a fixed white canvas: three factors and no extra views of either input."""
from pair_language import *
from canvas_span import basis
from itertools import permutations

KEYS=('fp','axis','space','both','norm','axis_norm','space_norm','full')


def score(f,Q,v,h,B,T,m):
    origin,V,_,_=basis(m)
    u=t.nn.functional.normalize(origin)
    a,b=f.double(),h.double()
    col=((a@u.T)@(b@u.T).T)
    full=(a@V.T)@(b@V.T).T
    space=full-col
    rp=(b-(b@V.T)@V).norm(dim=1)
    assert rp.min()>1.e-6
    # All factorial rows share the same cosine arithmetic, including FP.
    base=f@h.T
    out={'fp':base}
    for i,k in enumerate(KEYS[1:],1):
        z=base.double()
        if i&1:z-=col
        if i&2:z-=space
        if i&4:z/=rp
        out[k]=z
    p=post(B.double(),T)
    out['p376']=t.cat([post(x.double(),T)@p.T for x in Q.split(256)])
    return out


def analysis(maps,y):
    A=[maps[k] for k in KEYS]
    share={k:np.zeros_like(A[0]) for k in (1,2,4)}
    for seq in permutations(share):
        n=0
        for i in seq:
            share[i]+=(A[n+i]-A[n])/6
            n+=i
    err=float(np.max(abs(sum(share.values())-(A[7]-A[0]))))
    assert err<1.e-9
    effect={KEYS[k]:z for k,z in share.items()}
    effect.update(numerator=share[1]+share[2],numerator_last=A[7]-A[4],norm_last=A[7]-A[3],
                  space_last=A[7]-A[5],axis_last=A[7]-A[6])
    summary={k:deltas(z,y) for k,z in effect.items()}
    print('effects',{k:v[0] for k,v in summary.items()},flush=True)
    return dict(vs_fp={k:deltas(v-A[0],y) for k,v in maps.items() if k!='fp'},
        vs_p376=deltas(A[7]-maps['p376'],y),effects=summary,additivity_error=err)


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    old=earlier(j,sha,'error_triad')
    prior=earlier(j,sha,'canvas_span')
    T=T.double()
    s=score(f,Q,None,h,B,T,m)
    ck=shots(j,m,lambda *a:score(*a,m),s,T)
    rows,ranks,metrics,maps,L,Y=grade(j,s)
    s.clear()
    for k in ('fp','p376'):
        assert abs(np.subtract(metrics[k],old['metrics'][k])).max()<1.e-6
    # Previous endpoint used FP32 renormalization on both sides. Quantify any tied-rank differences.
    gap=np.subtract(metrics['full'],prior['metrics']['span_raw']).tolist()
    print('prior difference',gap,flush=True)
    assert abs(gap[0])<.01
    record('canvas_source',j,sha,ck,metrics,rows,ranks,L,Y,start,prior_delta=gap,bootstrap_by_class=10000,
        **analysis(maps,Y.cpu().numpy()))


if __name__=='__main__':main(run)
