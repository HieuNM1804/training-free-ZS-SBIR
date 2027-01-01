"""Exact positive-index decomposition before and after restricting lexical support."""
from direct_core import features,labels,post,init,save,t,np,interval
from core_competition import core,Path,json
from tf_sbir import metrics
from gallery import paths
import hashlib,time


def measure(s,L,Y,kd):
    order=s.argsort(dim=1,descending=True,stable=True)
    hit=(L[order]==Y[:,None]).double()
    c=hit.cumsum(1)
    g=hit*c/t.arange(1,len(L)+1,device=s.device)
    r=c[:,-1]
    h=c[:,199]
    assert r.min()>100
    S=g[:,:200].sum(1)
    T=g[:,200:].sum(1)
    H=(g*(c<=100)).sum(1)
    first100=H/100
    tail=(S+T-H)/(r-100)
    first=hit.argmax(1)+1
    assert (r>100).all()
    a=t.stack([(S+T)/r,S/h.clamp_min(1),c[:,99]/100,h/200,(h==0).double(),
               first.double()/100,S/r,T/r,first100,tail,S/200,h/100,H/r,(S+T-H)/r],1)*100
    assert (a[:,0]-a[:,6]-a[:,7]).abs().max()<1e-9
    assert (a[:,0]-a[:,12]-a[:,13]).abs().max()<1e-9
    if not kd:return a.cpu(),None
    rank=t.empty_like(order,dtype=t.float32)
    rank.scatter_(1,order,t.arange(1,len(L)+1,device=s.device,dtype=t.float32).expand_as(order))
    return a.cpu(),(1.-rank/(len(L)+1)).cpu()


def original(v,ranks,L,Y):
    ref=t.cat(v)
    z=t.cat(ranks)
    errors=[]
    means=[]
    for cap,p,cols in [(None,100,[0,2]),(200,200,[1,3])]:
        batch=metrics.metric_batches(zip(z,Y.cpu()),L.cpu(),cap,p,10)
        official=100*t.cat(list(batch)).double()
        errors.append(float((ref[:,cols]-official).abs().max()))
        assert errors[-1]<.001
        means.append(official.mean(0).tolist())
    return dict(err=errors,means=means,n=len(Y))


def group(rows,y,mask):
    x={k:v[mask] for k,v in rows.items()}
    labels=y[mask]
    delta=x['C']-x['p376']
    rel=delta[:,9]-delta[:,8]
    return dict(n=len(labels),classes=len(np.unique(labels)),
        metrics={k:v.mean(0).tolist() for k,v in x.items()},
        delta=[interval(d,labels) for d in delta.T],
        index_gap=interval(rel,labels),cutoff_gap=interval(delta[:,0]-delta[:,1],labels),
        numerator_gap=interval(delta[:,0]-delta[:,10],labels),
        kd_gap=interval(delta[:,10]-delta[:,1],labels),
        wins=[int((np.bincount(labels,weights=d)>0).sum()) for d in [delta[:,8],delta[:,9],rel]])


@t.inference_mode()
def run(j):
    t0=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    names,L,Y,pi=labels(j)
    ids,mask=core(T.device)
    p=post(B.double(),T)
    c,d=p[:,mask],p[:,~mask]
    del p
    rows={}
    rank={'p376':[],'C':[]}
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        q=post(Q[sl].double(),T)
        u=q[:,mask]@c.T
        v=q[:,~mask]@d.T
        for key,s in dict(fp=F[sl]@H.T,p376=u+v,U=u,C=u/c.sum(1),D=v/d.sum(1)).items():
            a,r=measure(s[:,pi],L,Y[sl],key in rank)
            rows.setdefault(key,[]).append(a)
            if r is not None:rank[key].append(r)
    print('scored',j,len(Y),time.monotonic()-t0)
    kd={}
    for k in ('p376','C'):
        kd[k]=original(rows[k],rank.pop(k),L,Y)
        print('official',j,k,kd[k],time.monotonic()-t0)
    y=Y.cpu().numpy()
    a={k:t.cat(v).numpy() for k,v in rows.items()}
    ref=json.loads(Path(__file__).with_name('label_ids_eval.json').read_bytes())
    keep=set(ids[mask.cpu().numpy()])
    sel=np.array([ref[n] in keep for n in names])[y]
    shared=set(paths('sketchy_1')[0])&set(paths('sketchy_2')[0])
    unique=np.array([n not in shared for n in names])[y]
    groups={k:group(a,y,b) for k,b in [('all',y>=0),('kept',sel),('unique',unique),('kept_unique',unique&sel)]}
    by_class={n:(a['C']-a['p376'])[y==i].mean(0).tolist() for i,n in enumerate(names)}
    out=dict(inputs=hashes,groups=groups,delta_by_class=by_class,kd=kd,workers=10,
             device=t.cuda.get_device_name(),seconds=time.monotonic()-t0,peak=t.cuda.max_memory_allocated())
    for k,z in groups.items():print(j,k,z['index_gap'],z['cutoff_gap'])
    save('ranking_depth',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
