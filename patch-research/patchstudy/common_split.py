"""Hold every shared query and every positive fixed while exchanging only negatives or AP depth."""
from direct_core import features,labels,post,init,save,t,np,interval
from gallery import paths
from core_competition import core
from tf_sbir import metrics
from pathlib import Path
import hashlib,time


def ranked(s,L,Y,pi,take_kd):
    L=L[pi]
    order=s[:,pi].argsort(dim=1,descending=True,stable=True)
    hit=(L[order]==Y[:,None]).double()
    c=hit.cumsum(1)
    g=hit*c/t.arange(1,len(L)+1,device=s.device)
    h=c[:,199]
    v=t.stack([g.sum(1)/c[:,-1],g[:,:200].sum(1)/h.clamp_min(1),c[:,99]/100,h/200,
        (h==0).double(),(hit.argmax(1)+1).double()/100,h/100,g[:,:200].sum(1)/c[:,-1].clamp_max(200)],1)*100
    ref=v.cpu()
    err=[]
    if take_kd:
        r=1.-(order.argsort(dim=1).float()+1)/(len(L)+1)
        assert (r.sort(1).values.diff(dim=1)>0).all()
        r=r.cpu()
        for cap,p,cols in [(None,100,[0,2]),(200,200,[1,3])]:
            pieces=metrics.metric_batches(zip(r,Y.cpu()),L.cpu(),cap,p,10)
            official=100*t.cat(list(pieces)).double()
            err.append(float((ref[:,cols]-official).abs().max()))
            assert err[-1]<.001,err
    return ref.numpy(),err


def collect(j,shared):
    F,H,Q,B,T,V,hashes=features(j)
    names,L,Y,pi=labels(j)
    gl=L[pi.argsort()]
    _,g,_,q,_=paths('sketchy_'+j)
    ig=[i for i,p in enumerate(g) if p.parent.name in shared]
    iq=[i for i,p in enumerate(q) if p.parent.name in shared]
    qnames=[str(q[i]) for i in iq]
    gnames=[str(g[i]) for i in ig]
    y=np.array([shared.index(q[i].parent.name) for i in iq])
    T=T.double()
    _,mask=core(T.device)
    f=F[iq]
    a=post(Q[iq].double(),T)
    p=post(B.double(),T)
    pc=p[:,mask]
    u=a[:,mask]@pc.T
    scores={'p376':a@p.T,'common':u/pc.sum(1),'cut':u,'fp':f@H.T}
    Y=Y[iq]
    check={}
    res={}
    replay={}
    for k,s in scores.items():
        base,err=ranked(s,gl,Y,pi,k in ('p376','common'))
        path,_=ranked(s,gl,Y,t.arange(len(g),device=T.device),False)
        check[k]=dict(kd=err,path_error=np.max(abs(path-base),0).tolist())
        res[k]=base
        replay[k]=path
        print(j,k,base.mean(0)[:4],err)
    contact={k:s[:,ig].detach().cpu() for k,s in scores.items()}
    arch=[w.cpu() for w in (f,H[ig],Q[iq],B[ig])]
    sha=[hashlib.sha256(('\n'.join(z)).encode()).hexdigest() for z in (qnames,gnames)]
    info=dict(inputs=hashes,nq=len(iq),ng=len(ig),sha=sha,check=check)
    return y,res,replay,contact,arch,info


def effects(a,b,y):
    def gap(x):return x['common']-x['p376']
    m=gap(a)
    n=gap(b)
    other=((n-m)[:,0]+(n-m)[:,1])/2
    depth=((n+m)[:,1]-(n+m)[:,0])/2
    total=n[:,1]-m[:,0]
    assert np.max(abs(total-other-depth))<1e-8
    return dict(gallery=interval(other,y),depth=interval(depth,y),total=interval(total,y),
                one=[interval(x,y) for x in m.T],two=[interval(x,y) for x in n.T])


@t.inference_mode()
def run():
    t0=time.monotonic()
    shared=sorted(set(paths('sketchy_1')[0])&set(paths('sketchy_2')[0]))
    assert len(shared)==4
    print(shared)
    y,a,ap,s1,f1,ref1=collect('1',shared)
    y2,b,bp,s2,f2,ref2=collect('2',shared)
    assert np.array_equal(y,y2) and ref1['sha']==ref2['sha']
    feat=[float((x-z).abs().max()) for x,z in zip(f1,f2)]
    scores={k:float((s1[k]-s2[k]).abs().max()) for k in s1}
    print('equal input errors',feat,scores)
    assert max(feat)<1e-4 and max(scores.values())<1e-4
    detail={}
    for i,name in enumerate(shared):
        v=y==i
        detail[name]=dict(n=int(v.sum()),one={k:r[v].mean(0).tolist() for k,r in a.items()},
                          two={k:r[v].mean(0).tolist() for k,r in b.items()})
    def restrict(x,mask):return {k:v[mask] for k,v in x.items()}
    kept=y!=shared.index('windmill')
    o=dict(one=ref1,two=ref2,features=feat,scores=scores,classes=detail,effect=effects(a,b,y),
        path=effects(ap,bp,y),kept=effects(restrict(a,kept),restrict(b,kept),y[kept]),
        device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),workers=10,
        seconds=time.monotonic()-t0)
    print('contribution',o['effect']['gallery'],o['effect']['depth'],o['kept']['gallery'],o['kept']['depth'])
    save('common_split','both',o)


if __name__=='__main__':
    init()
    run()
    print('DONE')
