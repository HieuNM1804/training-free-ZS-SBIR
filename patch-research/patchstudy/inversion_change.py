"""Compare fixed groups defined by original P376 probabilities after rankings are frozen."""
from inversion_audit import allocate,exact32,tags,PRIMARY,post,t,np
from inversion_terms import FIELDS
from direct_core import interval


def groups(j,names,rows,ranks,Y,L,P,Q,H,B,pi,T,keys):
    assert 'p376' in keys
    ids,sha=tags(names,T.device)
    use=ids.clamp_min(0)
    pt,tp=exact32(P)
    pt=pt[pi]
    p=P[:,use][pi].contiguous()
    c=(90*B.double()@(T[use]-T.mean(0)).T)[pi].contiguous()
    f=t.cat([post(x.double(),T)[:,use] for x in H.split(384)])[pi].contiguous()
    err=0.
    data={k:[] for k in keys}
    depth=int(j)-1
    tq=0
    for i in range(0,len(Q),160):
        sl=slice(i,i+160)
        r=ranks['fp'][sl].cuda()
        raw=post(Q[sl].double(),T)
        qt,n=exact32(raw)
        tq+=n
        a=raw[:,use].contiguous()
        for k in keys:
            h=ranks[k][sl].cuda().argsort(dim=1,descending=True)
            if depth:h=h[:,:200].contiguous()
            z,_=allocate(h,Y[sl],L,ids,a,p,c,f,qt,pt,r)
            err=max(err,float((z[:,PRIMARY].sum(1)+rows[k][sl,depth]-100).abs().max()))
            assert err<1.e-7
            data[k].append(z)
    assert not tq and not tp
    def get(r):
        z=t.cat(r).numpy()
        x={name:z[:,i] for i,name in enumerate(FIELDS)}
        return dict(target=x['target'],competitor=x['competitor'],
            photo_only=x['other_p']-x['other_both'],sketch_only=x['other_q']-x['other_both'],
            both=x['other_both'],neither=x['other']-x['other_p']-x['other_q']+x['other_both'],
            sketch_wrong=z[:,12:15].sum(1),unmapped=z[:,24],tie=z[:,25],photo_wrong=z[:,26],white=z[:,27])
    y=Y.cpu().numpy()
    d={k:get(z) for k,z in data.items()}
    return dict(mean={k:{name:float(x.mean()) for name,x in z.items()} for k,z in d.items()},
           delta={k:{name:interval(x-d['p376'][name],y) for name,x in z.items()} for k,z in d.items() if k!='p376'},
           err=err,map_sha=sha)
