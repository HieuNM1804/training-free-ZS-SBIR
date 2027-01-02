"""Identity versus retained mass beyond 16 independent photo words."""
from direct_core import features,post,labels,init,save,t,np,verified,interval,independent
from ranking_depth import measure,metrics
import multiprocessing as mp
import time

K=16
RANK_KEYS=('p376','head','expected','bins','two_p376','two_expected')


def mapping(p,key,priority=None):
    a,ix=p.sort(dim=1,descending=True,stable=True)
    h,idx=a[:,:K],ix[:,:K]
    b=h.sum(1,keepdim=True)
    z=t.zeros_like(p)
    if key=='head':
        return z.scatter_(1,idx,h)
    if key=='norm':
        return z.scatter_(1,idx,h/b)
    if key=='expected':
        return z.add_((1-b)/(p.shape[1]-K)).scatter_(1,idx,h)
    if key=='bins':
        n=K
        while n<a.shape[1]:
            v=a[:,n:2*n]
            v.copy_(v.mean(1,keepdim=True).expand_as(v))
            n*=2
        return z.scatter_(1,ix,a)
    if key.startswith('perm'):
        # Top words are blocked from the fixed random ordering. Assign the
        # sorted tail to the surviving IDs. Each row depends only on its photo.
        order=priority.expand_as(p).clone().scatter_(1,idx,len(priority))
        dst=order.argsort(dim=1)[:,:p.shape[1]-K]
        return z.scatter_(1,idx,h).scatter_(1,dst,a[:,K:])
    raise ValueError(key)


def verify(Q,B,T,priorities):
    z={}
    for key in ('head','norm','expected','bins',*priorities):
        def score(x,y):
            return post(x.double(),T)@mapping(post(y.double(),T),key,priorities.get(key)).T
        check=independent(score,Q,B)
        assert max(check['max_abs'])<1e-10
        z[key]=check['max_abs']
    p=post(B[:19].double(),T)
    a,ix=p.sort(dim=1,descending=True,stable=True)
    q=post(Q[:19].double(),T)
    idx=ix[:,:K]
    h=(q.gather(1,idx)*a[:,:K]).sum(1)
    z['analytic']=float((h+(1-q.gather(1,idx).sum(1))*(1-a[:,:K].sum(1))/(len(T)-K)
                       -(q*mapping(p,'expected')).sum(1)).abs().max())
    assert z['analytic']<1e-12
    for key,pri in priorities.items():
        u=mapping(p,key,pri)
        assert t.equal(u.sort(dim=1,descending=True).values,a)
        assert t.equal(u.gather(1,idx),a[:,:K])
    return z


def official(k):
    it=metrics.metric_batches(zip(ranks[k],ys),ls,0 if split=='1' else 200,100 if split=='1' else 200,1)
    kd=100*t.cat(list(it)).double()
    err=float((kd-rows[k][:,[int(split)-1,int(split)+1]]).abs().max())
    assert err<.001
    return dict(n=len(ys),mean=kd.mean(0).tolist(),err=err)


def differences(tables,y,j):
    cols=[0,1,8,9,2,3,4,5,11]
    out={}
    for prefix in ('','two_'):
        a={k[len(prefix):]:v for k,v in tables.items() if k.startswith(prefix) and not k[len(prefix):].startswith('two_')}
        a['perm_mean']=np.mean([a['perm'+str(i)] for i in range(42,45)],axis=0)
        effects={}
        for key in ('expected','head','norm','bins','perm_mean','perm42','perm43','perm44','fp'):
            if key not in a:continue
            d=a['p376']-a[key]
            effects[key]=[interval(d[:,i],y) for i in cols]
        for k in ('expected','perm_mean'):
            d=a['p376']-a[k]
            effects[k+'_late_early']=interval(d[:,9]-d[:,8],y)
        d=a['expected']-a['head']
        effects['expect_minus_head']=[interval(d[:,i],y) for i in cols]
        out[prefix+'p376']=effects
    return out


@t.inference_mode()
def run(j):
    global ranks,ys,ls,rows,split
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    file='fill_choice'+j+'.npz'
    hashes[file]=verified((file,'fill_choice_encode'))
    with np.load(file) as f:
        aug=t.tensor(f['views'][:,1],device=T.device)
        aug=t.where(t.tensor(f['same'],device=T.device)[:,None],Q,aug)
    priors={'perm'+str(seed):t.tensor(np.random.default_rng(seed).permutation(len(T)),
               device=T.device,dtype=t.int32) for seed in (42,43,44)}
    check=verify(Q,B,T,priors)
    names,L,Y,pi=labels(j)
    ys,ls,split=Y.cpu(),L.cpu(),j
    ranks={k:t.empty(len(Q),len(B),dtype=t.float32) for k in RANK_KEYS}
    rows={}
    p=post(B.double(),T)
    q=post(Q.double(),T)
    two=q.clone()
    for i in range(0,len(q),512):
        sl=slice(i,i+512)
        two[sl]=(q[sl]+post(aug[sl].double(),T))/2
    def grade(key,s,sl):
        x,r=measure(s[:,pi],L,Y[sl],key in ranks)
        rows.setdefault(key,[]).append(x)
        if r is not None:ranks[key][sl]=r
    for key in ('p376','head','norm','expected','bins',*priors):
        if key=='p376':r=p
        else:
            r=t.empty_like(p)
            for i in range(0,len(p),256):
                sl=slice(i,i+256)
                r[sl]=mapping(p[sl],key,priors.get(key))
            if key!='head':assert (r.sum(1)-1).abs().max()<1e-10
        for i in range(0,len(q),512):
            sl=slice(i,i+512)
            if key=='p376':grade('fp',F[sl]@H.T,sl)
            grade(key,q[sl]@r.T,sl)
            grade('two_'+key,two[sl]@r.T,sl)
        print(j,key,[[round(float(u),3) for u in t.cat(rows[tag]).mean(0)[[0,1,8,9]]]
                     for tag in [key,'two_'+key]],round(time.monotonic()-start,1))
        del r
    rows={k:t.cat(v) for k,v in rows.items()}
    with mp.get_context('fork').Pool(processes=len(RANK_KEYS)) as pool:
        kd=dict(zip(RANK_KEYS,pool.map(official,RANK_KEYS)))
    ranks.clear()
    y=ys.numpy()
    tables={k:v.numpy() for k,v in rows.items()}
    out=dict(k=K,hashes=hashes,check=check,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),
             metrics={k:v.mean(0).tolist() for k,v in tables.items()},kd=kd,workers=len(RANK_KEYS),
             effect=differences(tables,y,j),by_class={name:{k:float(v[y==c,int(j)-1].mean())
                         for k,v in tables.items()} for c,name in enumerate(names)})
    out['seconds']=time.monotonic()-start
    print(j,out['effect']['p376']['expected'][:4],out['seconds'])
    save('tail_identity',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
