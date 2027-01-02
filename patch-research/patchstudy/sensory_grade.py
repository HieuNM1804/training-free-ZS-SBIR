"""Fixed ratings on the photo side. No image receives information from another example."""
from direct_core import features,labels,post,init,save,t,np,verified
from template_retention_bank import words
from core_competition import core
from template_retention import report
from paired_grade import losses
from ranking_depth import measure
from direct_verify import pixels,replay
from gallery import load
from pathlib import Path
import hashlib,time

DIGEST='ca38de85a0856560ed2684209acb3d236e46a429342c019331c8843203a27d57'


def bank():
    data=Path(__file__).with_name('sensory.bin').read_bytes()
    assert hashlib.sha256(data).hexdigest()==DIGEST
    ids,v,h,a=np.frombuffer(data,dtype='<f8').reshape(-1,4).T
    assert np.array_equal(ids,words())
    ix=v>=0
    v,h,a=v[ix],h[ix],a[ix]
    group=100*np.floor(v)+ids[ix]//4096
    hp=h.copy()
    rng=np.random.default_rng(42)
    for g in np.unique(group):
        hp[group==g]=rng.permutation(h[group==g])
    match=np.empty_like(v)
    match[np.argsort(-v,kind='stable')]=np.sort(v*h)[::-1]
    spec=dict(test=v*h,visual=v,haptic=h,square=v*v,audio=v*a,perm=v*hp,match=match)
    weights={}
    for k,w in spec.items():
        full=np.ones(len(ix))
        full[ix]=w/w.mean()
        assert abs(full.mean()-1)<1e-12 and np.all(full>=0)
        weights[k]=t.tensor(full,device='cuda')
    assert (np.abs(np.sort(weights['test'].cpu().numpy())-np.sort(weights['match'].cpu().numpy()))<1e-12).all()
    assert np.allclose(np.sort(h),np.sort(hp))
    weights['core']=core('cuda')[1].double()
    return weights,t.tensor(ix,device='cuda'),dict(count=int(ix.sum()),total=len(ix),
        shuffled=int((h!=hp).sum()),groups=int(len(np.unique(group))),
        summaries={k:[float(w.mean()),float(w.min()),float(w.max())] for k,w in spec.items()})


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    weights,mask,stats=bank()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    hashes['sensory.bin']=DIGEST
    denom={k:P@w for k,w in weights.items()}
    assert all(float(x.min())>0 for x in denom.values())
    file='open'+j+'.npz'
    hashes[file]=verified((file,'open_encode'))
    with np.load(file) as src:
        Z=t.tensor(src['q'][:,0],device=T.device)
        Z[src['mass'][:,0]==0]=Q[src['mass'][:,0]==0]
    w=weights['test']
    def score(x,y):
        index=post(y[2].double(),T)*w
        return post(x[1].double(),T)@(index/index.sum(1,keepdim=True)).T
    def ref(iq):
        return ((post(Q[iq].double(),T)*w)@P.T)/denom['test']
    ck=pixels(j,v,score,ref)
    m=ref(slice(0,27))[:,:71]
    idx=P[:71]*w
    ck['algebra']=float((m-post(Q[:27].double(),T)@(idx/idx.sum(1,keepdim=True)).T).abs().max())
    assert ck['algebra']<1e-10
    names,L,Y,pi=labels(j)
    ranks={k:t.empty(len(Q),len(B),dtype=t.float32) for k in (*weights,'fp','p376','two','numerator','denominator')}
    rows={}
    masses=[]
    for i in range(0,len(Q),384):
        sl=slice(i,i+384)
        q=post(Q[sl].double(),T)
        masses.append(q@mask.double())
        d=dict(fp=F[sl]@H.T,p376=q@P.T,two=((q+post(Z[sl].double(),T))*.5)@P.T)
        d['denominator']=d['p376']/denom['test']
        for k,weight in weights.items():
            s=(q*weight)@P.T
            if k=='test':d['numerator']=s
            d[k]=s/denom[k]
        assert float(d['test'].max())<=1+1.e-12
        for k,s in d.items():
            a,r=measure(s[:,pi],L,Y[sl],True)
            rows.setdefault(k,[]).append(a)
            ranks[k][sl]=r
        if i%3840==0:print(j,i,round(time.monotonic()-start,2))
    stats['q_p_mass']=[float(t.cat(masses).mean()),float((P@mask.double()).mean())]
    out=report(j,names,rows,L,Y,ck,hashes)
    rows={k:t.cat(a) for k,a in rows.items()}
    out['loss']=losses(j,rows,ranks,names,Y,L,P,Q,pi,T)
    print(j,{k:round(a[0],4) for k,a in out['metrics'].items()},out['loss']['change']['111'])
    out['kd']=replay(j,rows,ranks,L,Y)
    out.update(workers=min(len(ranks),9),stats=stats,seconds=time.monotonic()-start)
    save('sensory_grade',j,out)


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(j,v)
    print('DONE')
