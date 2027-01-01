"""Can the discrepancy between two reflection sensitivities identify which score wins?"""
from alternative_evidence import log_m
from direct_core import features,labels,post,evaluate,init,save,t,np,verified,interval
from second_order import compare
from torch.nn.functional import normalize
from scipy.stats import hypergeom,rankdata
from pathlib import Path
import time


def tests(q,u,f,v,T):
    def sphere(a,b):
        h=(90**2/4)
        sim=(normalize(a)*normalize(b)).sum(1).clamp(-1,1)
        return log_m(sim.new_tensor(h))-log_m((h/2)*(1+sim))
    def disc(a,b):
        return -(a.sqrt()*b.sqrt()).sum(1).log()
    p=post(q,T)
    flipped=post(u,T)
    a=disc(p,flipped)
    b=sphere(f,v)
    d=disc(post(f,T),post(v,T))
    c=sphere(q,u)
    y=-(p*p.log()).sum(1)
    return dict(relative=a-b,text=a,fp=-b,entropy=y,angle=c,both_text=a-d,both_sphere=c-b)


def auc(x,y,positive,negative):
    def pair(a,b):
        n=len(a)
        m=len(b)
        rank=rankdata(np.r_[a,b],method='average')
        return 100*(rank[:n].sum()-n*(n+1)/2)/(n*m)
    counts=[int(positive.sum()),int(negative.sum())]
    classes=np.intersect1d(y[positive],y[negative])
    out=dict(n=counts,common=int(len(classes)),all={},within={})
    out['support']=[[int(((y==c)&positive).sum()),int(((y==c)&negative).sum())] for c in classes]
    out['rate']=[float((x['relative'][mask]>0).mean()) for mask in [positive,negative]]
    if len(classes)==0:
        out['all']={k:float(pair(v[positive],v[negative])) for k,v in x.items()}
        return out
    r={}
    for k,v in x.items():
        out['all'][k]=float(pair(v[positive],v[negative]))
        r[k]=np.array([pair(v[(y==c)&positive],v[(y==c)&negative]) for c in classes])
        out['within'][k]=interval(r[k],classes)
    out['vs_entropy']=interval(r['relative']-r['entropy'],classes)
    return out


@t.inference_mode()
def run(j):
    for _ in range(100):
        log=Path('mirror_encode.log').read_text()
        if j+' mirror ' in log:break
        if 'Traceback' in log:raise RuntimeError(log[-450:])
        time.sleep(2)
    F,H,Q,B,T,V,hashes=features(j)
    path='mirror'+j+'.npy'
    hashes[path]=verified((path,'mirror_encode'))
    G,U=t.tensor(np.load(path),device='cuda',dtype=t.float64).unbind(1)
    Q,T=Q.double(),T.double()
    X=F.double()
    batches=[]
    for i in range(0,len(Q),384):
        sl=slice(i,i+384)
        z=tests(Q[sl],U[sl],X[sl],G[sl],T)
        batches.append(z)
    sign=t.cat([z['relative'] for z in batches])
    one=tests(Q[:1],U[:1],X[:1],G[:1],T)
    err=max(float((batches[0][k][:1]-v).abs().max()) for k,v in one.items())
    assert err<1e-10
    r={k:t.cat([z[k] for z in batches]).cpu().numpy() for k in one}
    assert all(np.isfinite(z).all() for z in r.values())
    names,L,Y,pi=labels(j)
    bank=post(B.double(),T)
    rows={}
    for i in range(0,len(Q),512):
        sl=slice(i,i+512)
        k=post(Q[sl],T)@bank.T
        f=F[sl]@H.T
        use=sign[sl,None]>0
        for key,s in dict(p376=k,fp=f,test=t.where(use,f.double(),k)).items():
            rows.setdefault(key,[]).append(evaluate(s[:,pi],L,Y[sl],j).cpu())
    a={k:t.cat(l).double().numpy() for k,l in rows.items()}
    y=Y.cpu().numpy()
    q=a['fp']
    p=a['p376']
    mask=r['relative']>0
    assert np.array_equal(a['test'],np.where(mask[:,None],q,p))
    cut=hypergeom.ppf(.95,len(L),np.bincount(L.cpu().numpy()),200)[y]
    h=q[:,4]
    b=p[:,4]
    diff=q[:,0]-p[:,0]
    tight=auc(r,y,(h>cut)&(b==0),(b>cut)&(h==0))
    broad=auc(r,y,diff>=5,diff<=-5)
    a['oracle']=np.where(diff[:,None]>0,q,p)
    out=compare(a,y)
    out.update(inputs=hashes,check=err,tight=tight,broad=broad,fp_share=float(mask.mean()),
        signs={k:np.quantile(v,[.05,.25,.5,.75,.95]).tolist() for k,v in r.items()},
        oracle_gain=interval(diff.clip(min=0),y),
        oracle_5=interval(diff*(diff>=5),y),device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    print(j,'AP',{k:round(v[0],3) for k,v in out['metrics'].items()},out['fp_share'])
    print(j,broad['within']['relative'],broad['within']['entropy'],tight['common'],tight['rate'])
    save('mirror_reliability',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
