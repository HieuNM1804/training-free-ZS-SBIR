"""Keep either sorted probability mass or exact word order of each original photo."""
from direct_core import features,labels,post,evaluate,independent,init,save,t,np,verified,interval
from second_order import compare
from scipy.stats import hypergeom


def hybrids(b,g,T):
    a=post(b.double(),T)
    c=post(g.double(),T)
    u,i=a.sort(dim=1,descending=True,stable=True)
    v,k=c.sort(dim=1,descending=True,stable=True)
    def assign(m,p):return t.empty_like(m).scatter_(1,p,m)
    err=t.maximum((a-assign(u,i)).abs().max(),(c-assign(v,k)).abs().max())
    return dict(BB=a,BG=assign(v,i),GB=assign(u,k),GG=c,B45=post(b.double()/2,T)),err


def report(rows,threshold,y):
    o=compare(rows,y,'BB')
    base=rows['BB'][:,4]
    none=base==0
    strong=base>threshold
    fp=rows['fp'][:,4]>threshold
    d={}
    for k,row in rows.items():
        x=row[:,4]
        new=none&(x>0)
        higher=none&(x>threshold)
        cleared=none&fp
        d[k]=dict(recover=int(new.sum()),high=int(higher.sum()),high_no_fp=int((higher&~fp).sum()),
            lost=int(((x==0)&(base>0)).sum()),lost_high=int((strong&(x==0)).sum()),
            lost_below=int((strong&(x<=threshold)).sum()),
            mean=float(x[none].mean()),median_on_recovery=float(np.median(x[new])) if new.any() else None,
            mean_ap=float(row[none,0].mean()),first_correct=int((none&(row[:,3]==1)).sum()),
            high_rate=interval(100.*(x[none]>threshold[none]),y[none]),
            high_in_fp=interval(100.*(x[cleared]>threshold[cleared]),y[cleared]),
            more20=int(((x>=20)&none).sum()),more100=int(((x>=100)&none).sum()))
    order=rows['GB'][:,4]>threshold
    shape=rows['BG'][:,4]>threshold
    r=rows['GG'][:,4]>threshold
    d2=dict(n=int(none.sum()),nfp=int((none&fp).sum()),nclass=int(len(np.unique(y[none]))),
            over_chance=interval((order.astype(float)-shape)[none]*100,y[none]),
            diff_ap=interval((rows['GB']-rows['BG'])[:,0],y),
            diff_high_all=interval((order.astype(float)-shape)*100,y),
            both=int((none&order&shape).sum()),
            order_only=int((none&order&~shape).sum()),mass_only=int((none&~order&shape).sum()),
            neither_gg=int((none&~order&~shape&r).sum()),
            threshold=[int(threshold.min()),int(threshold.max())])
    fac={}
    for k in ('order','mass'):
        a,b=('GB','BG') if k=='order' else ('BG','GB')
        effect=(rows[a]-rows['BB']+rows['GG']-rows[b])/2
        fac[k]=[interval(effect[:,i],y) for i in [0,2,3,4,5]]
    o.update(diagnostic=d,contrast=d2,factors=fac)
    return o


@t.inference_mode()
def run(j):
    F,H,Q,B,T,V,hashes=features(j)
    U=T.double()
    path='layout_photo'+j+'.npz'
    hashes[path]=verified((path,'layout_photo'))
    G=t.tensor(np.load(path)['x'],device='cuda')
    def trial(q,g):
        x=hybrids(*g.chunk(2,1),U)[0]
        return post(q.double(),U)@x['GB'].T
    checks=independent(trial,Q,t.cat([B,G],1))
    assert max(checks['max_abs'])<1e-9
    gallery={}
    err=t.zeros((),device=T.device,dtype=t.float64)
    for i in range(0,len(B),384):
        sl=slice(i,i+384)
        d,e=hybrids(B[sl],G[sl],U)
        err=t.maximum(err,e)
        for k,v in d.items():
            if k not in gallery:
                gallery[k]=t.empty((len(B),len(T)),device=T.device,dtype=t.float64)
            gallery[k][sl]=v
    assert err==0
    names,L,Y,pi=labels(j)
    rows={}
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        q=post(Q[sl].double(),U)
        for k in [*gallery,'fp']:
            s=F[sl]@H.T if k=='fp' else q@gallery[k].T
            rows.setdefault(k,[]).append(evaluate(s[:,pi],L,Y[sl],j).cpu())
    y=Y.cpu().numpy()
    threshold=hypergeom.ppf(.95,len(B),np.bincount(L.cpu().numpy()),200)[y]
    z=report({k:t.cat(v).double().numpy() for k,v in rows.items()},threshold,y)
    z.update(inputs=hashes,err=float(err),independent=checks,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    print(j,{k:round(v[0],3) for k,v in z['metrics'].items()},z['contrast'])
    print(j,{k:[v['recover'],v['high'],v['lost_high']] for k,v in z['diagnostic'].items()})
    save('layout_recovery',j,z)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
