"""No new deployable method. Hold the label-informed direction fixed and vary only the eligible names."""
import time,json
from pathlib import Path
from direct_core import features,post,verified,labels,init,save,t,np,interval
from proposal_grade import oracle_name,nominate
from location_test import permits
from error_triad import tags
from direct_verify import replay
from ranking_depth import measure


def rank(q):
    idx=q.argsort(dim=1,descending=True,stable=True)
    return t.empty_like(idx,dtype=t.int32).scatter_(1,idx,t.arange(1,len(q[0])+1,
                                            dtype=t.int32,device=q.device).expand_as(idx))


def build(q,F,V,E,A,T):
    m=permits(q,V,E,A,T)
    rq=rank(q)
    eligible=rq>32
    rf=rank(post(F.double(),T).masked_fill(~eligible,-1))
    n=m['any'].sum(1,keepdim=True)
    k=m['test'].sum(1,keepdim=True)
    masks=dict(any=m['any'],q=eligible&(rq<=32+n),f=eligible&(rf<=n),
          test=m['test'],order=m['order'],short=eligible&(rq<=32+k),all=eligible)
    for name,z in masks.items():
        if name!='all':
            ref=n if name in ['any','q','f'] else k
            assert t.equal(z.sum(1,keepdim=True),ref)
    return masks,rq


def record(a,y,change,chosen,src,ctrl):
    only=chosen[src]&~chosen[ctrl]
    reverse=chosen[ctrl]&~chosen[src]
    shared=chosen[src]&chosen[ctrl]
    x=change*only
    b=change*reverse
    common=change*shared
    assert np.max(abs(x-b-(a[src]-a[ctrl])))<1.e-8
    return dict(only=int(only.sum()),reverse=int(reverse.sum()),both=int(shared.sum()),
                unique_gain=interval(x,y),reverse_gain=interval(b,y),common_gain=interval(common,y),
                delta=interval(x-b,y),oracle_delta=interval(np.maximum(x,0)-np.maximum(b,0),y))


@t.inference_mode()
def run(j):
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    file='erase'+j+'.npz'
    hashes[file]=verified((file,'stroke_erase'))
    with np.load(file) as o:
        E=t.tensor(o['removed'],device=T.device)
        A=t.tensor(o['active'],device=T.device)
    file='open'+j+'.npz'
    hashes[file]=verified((file,'open_encode'))
    with np.load(file) as src:
        Z=t.tensor(src['q'][:,0],device=T.device)
        Z[src['mass'][:,0]==0]=Q[src['mass'][:,0]==0]
    names,L,Y,pi=labels(j)
    pt=nominate(P)[0][:,-1]
    bank={}
    positions=t.empty(len(Q),len(T),device=T.device,dtype=t.int32)
    for i in range(0,len(Q),48):
        sl=slice(i,i+48)
        masks,positions[sl]=build(post(Q[sl].double(),T),F[sl],V[sl,1:].cuda(),E[sl],A[sl],T)
        for k,z in masks.items():
            if k not in bank:bank[k]=t.empty(len(Q),len(T),device=T.device,dtype=t.bool)
            bank[k][sl]=z
    print(j,'eligible lists frozen',round(time.monotonic()-start,2))
    del E
    ids,hashes['mapping']=tags(names,Y.device)
    valid=ids[Y]>=0
    ix=t.arange(len(Q),device=Y.device)
    sel=ids[Y].clamp_min(0)
    chosen={k:(valid&z[ix,sel]).cpu().numpy() for k,z in bank.items()}
    counts={k:float(z.sum(1).double().mean()) for k,z in bank.items()}
    rank0=positions[ix,sel].cpu().numpy()
    del bank,positions
    # Every diagnostic row can take only the original ranking or the exact-name ranking.
    keys=('fp','p376','two',*chosen)
    ranks={k:t.empty(len(Q),len(P),dtype=t.float32) for k in keys}
    rows={k:[] for k in keys}
    for i in range(0,len(Q),384):
        sl=slice(i,i+384)
        q=post(Q[sl].double(),T)
        s=(q@P.T)[:,pi]
        z=oracle_name(q,P,s,ids,Y[sl],pt,pi)['cap']
        d=dict(fp=(F[sl]@H.T)[:,pi],p376=s,two=(((q+post(Z[sl].double(),T))*.5)@P.T)[:,pi],all=z)
        a={k:measure(r,L,Y[sl],True) for k,r in d.items()}
        for k in keys:
            if k in a:row,r=a[k]
            else:
                take=t.from_numpy(chosen[k][sl])[:,None]
                row,r=[t.where(take,u,v) for u,v in zip(a['all'],a['p376'])]
                if not i:
                    test=measure(t.where(take.cuda(),z,s),L,Y[sl],True)
                    assert t.equal(test[1],r) and t.allclose(test[0],row)
            rows[k].append(row)
            ranks[k][sl]=r
    rows={k:t.cat(a) for k,a in rows.items()}
    y=Y.cpu().numpy()
    col=int(j)-1
    metrics={k:v.mean(0)[[col,col+2,4,5,11]].tolist() for k,v in rows.items()}
    ap={k:v[:,col].numpy() for k,v in rows.items()}
    base=ap['p376']
    diff=ap['all']-base
    cases=dict(outside=chosen['all'],mid=chosen['all']&(rank0<=512),tail=chosen['all']&(rank0>512))
    records={}
    for k,m in chosen.items():
        delta=ap[k]-base
        assert np.max(abs(delta-diff*m))<1.e-8
        records[k]=dict(n=int(m.sum()),allowed=counts[k],delta=interval(delta,y),
            best=interval(np.maximum(base,ap[k]),y),vs_two=interval(ap[k]-ap['two'],y),
            bands={f:dict(total=int(ok.sum()),cover=int((m&ok).sum()),gain=interval(delta*ok,y))
                   for f,ok in cases.items()})
    comparisons={k+'_'+c:record(ap,y,diff,chosen,k,c) for k,c in
                 [('any','q'),('any','f'),('test','order'),('test','short')]}
    for tag0 in ('location_grade','proposal_grade'):
        file=tag0+'_'+j+'.json'
        hashes[file]=verified((file,tag0))
        old=json.loads(Path(file).read_bytes())
        if tag0=='location_grade':
            for k in ('test','any','order'):
                assert abs(old['counts'][k][0]-counts[k])<1.e-8
                for f in cases:
                    assert old['diagnostic']['recovery'][f]['rate'][k][0]==records[k]['bands'][f]['cover']
        else:
            assert np.allclose(old['metrics']['p376_cap_name'],metrics['all'],atol=1e-8,rtol=0)
    print(j,{k:round(v[0],3) for k,v in metrics.items()},comparisons['any_q'])
    kd=replay(j,rows,ranks,L,Y)
    save('patch_ceiling',j,dict(metrics=metrics,kd=kd,records=records,comparisons=comparisons,inputs=hashes,
          seconds=time.monotonic()-start,workers=9,peak=t.cuda.max_memory_allocated(),device=t.cuda.get_device_name()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
