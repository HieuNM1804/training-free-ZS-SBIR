"""Estimate the probability of the canonical intra-cell arrangement given a photo word."""
from tile_encode import unpack,load,paths,Images,extract
from fill_choice_encode import visual
from direct_core import init,save,features,interval,t,np,post,verified,labels
from template_retention import report
from direct_verify import replay
from ranking_depth import measure
from inversion_change import groups
import time
from pathlib import Path


def condition(u,T):
    law=post(u.flatten(0,1).double(),T).reshape(len(u),8,-1)
    return law[:,0]/law.sum(1),law


def score(u,P,T,perm):
    inside,a,b=unpack(u)
    w,qs=condition(inside,T)
    q=qs[:,0]
    test=w@P.T
    avg=qs.mean(1)
    ctrl=avg@P.T
    counter=condition(a,T)[0]
    other=condition(b,T)[0]
    ordered=t.empty_like(w).scatter_(1,q.argsort(dim=1,descending=True,stable=True),
                                      w.sort(dim=1,descending=True).values)
    stats=t.stack([w.mean(1),(w*q).sum(1),w.amax(1),q.amax(1)],1)
    d=dict(test=test,mean=ctrl,ratio=(q@P.T)/(8*ctrl),address=counter@P.T,
           joint=other@P.T,ordered=ordered@P.T,permuted=w[:,perm]@P.T,original=q@P.T)
    return d,stats


def pixels(j,v,T,u,P,n=12):
    _,g,_,q,_=paths('sketchy_'+j)
    def read(files,ids):
        ds=Images([files[k] for k in ids])
        return t.stack([ds[k] for k in range(len(ids))]).cuda()
    def run(x,b):
        z=unpack(extract(v,read(q,x))[0])[0]
        p=post(visual(v,read(g,b))[2].double(),T)
        return condition(z,T)[0]@p.T
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ie=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    w,qs=condition(unpack(u[iq])[0],T)
    ref=w@P.T
    explicit=(qs[:4,0,None]*P[None,:7]/qs[:4].sum(1)[:,None]).sum(-1)
    delta=float((ref[:4,:7]-explicit).abs().max())
    assert delta<1e-12 and t.allclose((qs/qs.sum(1,keepdim=True)).sum(1),t.ones_like(w))
    high=ref.argmax(1).tolist()
    a=t.stack([run([i],[k])[0,0] for i,k in zip(iq,ie)])
    b=run(iq,ie)
    c=run(iq[::-1]+iq[:3],high+ie[::-1]+ie)
    d=run(iq,high+ie)
    e=run(iq[::-1]+iq,ie)
    err=[a-b.diag(),b-ref[:,ie],b-c[:n,n:2*n].flip([0,1]),b-c[:n,2*n:].flip(0),b[:3]-c[n:,2*n:],
         b-d[:,n:],d-ref[:,high+ie],b-e[n:],b-e[:n].flip(0)]
    mx=[float(x.abs().max()) for x in err]
    assert max(mx)<2e-4
    return dict(errors=mx,strict_higher=int((ref.max(1).values>ref[:,ie].diag()).sum()),pairs=n,
                tol=2e-4,explicit=delta)


def wait(j):
    for _ in range(450):
        txt=Path('tile_encode.log').read_text()
        if 'tile_encode_'+j+'.json ' in txt:return
        if 'Traceback' in txt:raise RuntimeError(txt[-320:])
        time.sleep(2)
    raise TimeoutError(j)


@t.inference_mode()
def run(j,v):
    wait(j)
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    file='tile_views'+j+'.npy'
    hashes[file]=verified((file,'tile_encode'))
    u=t.tensor(np.load(file),device=T.device)
    ck=pixels(j,v,T,u,P)
    file='open'+j+'.npz'
    hashes[file]=verified((file,'open_encode'))
    with np.load(file) as src:
        Z=t.tensor(src['q'][:,0],device=T.device)
        Z[src['mass'][:,0]==0]=Q[src['mass'][:,0]==0]
    names,L,Y,pi=labels(j)
    ranks={}
    rows={}
    diag=[]
    perm=t.tensor(np.random.default_rng(42).permutation(len(T)),device=T.device)
    for i in range(0,len(Y),192):
        sl=slice(i,i+192)
        q=post(Q[sl].double(),T)
        d,x=score(u[sl],P,T,perm)
        diag.append(x)
        d.update(fp=F[sl]@H.T,p376=q@P.T,two=((q+post(Z[sl].double(),T))*.5)@P.T)
        assert float(d['test'].max())<1+1e-12
        for k,s in d.items():
            a,r=measure(s[:,pi],L,Y[sl],True)
            if k not in ranks:ranks[k]=t.empty(len(Y),len(L),dtype=t.float32)
            rows.setdefault(k,[]).append(a)
            ranks[k][sl]=r
        if i%3840==0:print(j,i,round(time.monotonic()-start,2))
    out=report(j,names,rows,L,Y,ck,hashes)
    print(j,{k:round(w[0],3) for k,w in out['metrics'].items()})
    rows={k:t.cat(a) for k,a in rows.items()}
    out['inversions']=groups(j,names,rows,ranks,Y,L,P,Q,H,B,pi,T,['p376','two','test','ordered','address','joint'])
    print(j,'target group',out['inversions']['delta']['test']['photo_only'])
    out['kd']=replay(j,rows,ranks,L,Y)
    out.update(workers=9,seconds=time.monotonic()-start,stats=t.cat(diag).mean(0).tolist())
    save('tile_grade',j,out)


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(j,v)
    print('DONE')
