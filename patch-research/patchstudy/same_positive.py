"""Same-photo changes in negative precedences and log support under vocabulary restriction."""
from direct_core import features,labels,post,init,save,t,np,interval
from core_competition import core,Path,json
from gallery import paths


def pos_metrics(s,L,Y):
    order=s.argsort(dim=1,descending=True,stable=True)
    hit=t.eq(L[order],Y[:,None])
    c=hit.cumsum(1)
    rank=t.arange(1,len(L)+1,device=s.device)
    wrong=rank-c
    pre=100*c.double()/rank
    full=(pre*hit).sum(1)/c[:,-1]
    return t.empty_like(wrong).scatter_(1,order,wrong),t.empty_like(pre).scatter_(1,order,pre),full


def group(x,y,mask):
    z=x[mask]
    labels=y[mask]
    high,low,random,other=[z[:,i] for i in range(4)]
    comp={k:[interval(v,labels) for v in a.T] for k,a in [
        ('fp',high-low),('random',random-other),('net',high-low-random+other)]}
    return dict(n=len(z),classes=len(np.unique(labels)),means=z.mean(0).tolist(),contrast=comp)


@t.inference_mode()
def run(j):
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    ids,mask=core(T.device)
    names,L,Y,pi=labels(j)
    p=post(B.double(),T)[pi]
    c=p[:,mask]
    v=p[:,~mask]
    b=c.sum(1)
    out=[]
    errors=[]
    metrics=[]
    rng=t.Generator(device=T.device).manual_seed(42)
    for i in range(0,len(Y),256):
        sl=slice(i,i+256)
        q=post(Q[sl].double(),T)
        U=q[:,mask]@c.T
        V=q[:,~mask]@v.T
        P=U+V
        C=U/b
        f=(F[sl]@H.T)[:,pi]
        truth=Y[sl,None]==L[None]
        n=truth.sum(1)
        assert n.min()>100
        high=f.masked_fill(~truth,-t.inf).argsort(dim=1,descending=True,stable=True)[:,:100]
        random=t.rand(f.shape,generator=rng,device=f.device).masked_fill(~truth,-t.inf).topk(100,1).indices
        e,a,ap=pos_metrics(P,L,Y[sl])
        r,g,ag=pos_metrics(C,L,Y[sl])
        cut=(U/P).log()
        divide=-b.log()
        tot=cut+divide
        errors.append((tot-C.log()+P.log()).abs().max())
        def extract(z):
            z=z.expand_as(P).double()
            total=(z*truth).sum(1)
            def means(ix):
                m=z.gather(1,ix).sum(1)
                return m/100,(total-m)/(n-100)
            return t.stack([*means(high),*means(random)],1)
        row=t.stack([extract(z) for z in [f,e,r,r-e,t.log1p(r.double())-t.log1p(e.double()),
              a,g,g-a,cut,divide,tot,P.log(),C.log()]],2)
        replay=(100*row[:,0,7]+(n-100)*row[:,1,7])/n
        errors.append((replay-ag+ap).abs().max())
        metrics.append(t.stack([ap,ag],1))
        out.append(row.cpu())
    data=t.cat(out).numpy()
    y=Y.cpu().numpy()
    lookup=json.loads(Path(__file__).with_name('label_ids_eval.json').read_bytes())
    pool=set(ids[mask.cpu().numpy()])
    sel=np.array([lookup[k] in pool for k in names])[y]
    shared=set(paths('sketchy_1')[0])&set(paths('sketchy_2')[0])
    unique=np.array([k not in shared for k in names])[y]
    stats={k:group(data,y,m) for k,m in [('all',y>=0),('kept',sel),('unique',unique),('kept_unique',unique&sel)]}
    err=float(t.stack(errors).max())
    assert err<1e-9
    summary={k:np.mean(data[y==i,0]-data[y==i,1],axis=0).tolist() for i,k in enumerate(names)}
    ap=t.cat(metrics).mean(0).tolist()
    print(j,ap,err)
    for k,x in stats.items():print(k,[round(z[0],4) for z in x['contrast']['fp']])
    save('same_positive',j,dict(groups=stats,inputs=hashes,map_all=ap,error=err,by_class=summary,
                 device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
