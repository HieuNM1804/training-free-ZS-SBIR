"""Diagnostic on photographs only. Compare last-edge stability at fixed term and P376 confidence."""
from stable_terms import *
from bilateral_bank import load_bank,check_bank,main


def witnesses(h,v,minus,B,T):
    x=(90*B.double())@T.T
    ids=x.argsort(dim=1,descending=True,stable=True)[:,:32].contiguous()
    def gather(z):
        return (90*z.double()@T.T).log_softmax(-1).gather(1,ids)
    def patches(z):
        return ((90*z.double())@T.T).log_softmax(-1).gather(2,ids[:,None].expand(-1,49,-1))
    logp=x.log_softmax(1).gather(1,ids)
    full=gather(h)
    low=patches(minus).amin(1)
    mx=patches(v).amax(1)
    return ids,t.stack([logp,full,low,low-full,mx],2)


def word_ci(v):
    rng=np.random.default_rng(42)
    out=[]
    for _ in range(100):
        ix=rng.integers(len(v),size=(100,len(v)))
        out.append(v[ix].mean(1))
    return [float(v.mean()),*np.quantile(np.concatenate(out),[.025,.975]).tolist()]


def group(data,classes,word,ok,cut,k):
    # Each pair is formed within a held-out half, adjacent after sorting by B.
    z=data
    i=np.flatnonzero((word[:-1]==word[1:])&(ok[:-1]!=ok[1:])&(abs(z[1:,0]-z[:-1,0])<=cut))
    diff=z[i]-z[i+1]
    y=ok[i].astype(int)
    obs=50+50*np.sign(diff)*(2*y[:,None]-1)
    lab=np.where(y,classes[i],classes[i+1])
    opp=np.where(y,classes[i+1],classes[i])
    assert (lab!=opp).all()
    tokens=word[i]
    return dict(half=k,obs=obs,lab=lab,opp=opp,tokens=tokens,direction=y)


def report(items):
    d={n:np.concatenate([x[n] for x in items]) for n in ['obs','lab','opp','tokens','direction']}
    y,word=d['direction'],d['tokens']
    nclass=max(d['opp'].max(),d['lab'].max())+1
    totals=np.bincount(word*2+y,minlength=32875*2).reshape(-1,2)
    mask=(totals[word]>0).all(1)
    use=word[mask]
    ix=np.unique(use)
    ww=.5/totals[use,y[mask]]
    assert len(ix)>0 and abs(ww.sum()-len(ix))<1.e-7
    pos=d['lab'][mask]
    neg=d['opp'][mask]
    weights=ww
    def byword(v):
        return np.bincount(use,weights=v*weights,minlength=32875)[ix]
    def byclass(v):
        # Resample the target class of the successful word, retaining its paired alternative.
        vals=np.bincount(pos,weights=v*weights,minlength=nclass)
        mass=np.bincount(pos,weights=weights,minlength=nclass)
        keep=mass>0
        n=int(keep.sum())
        rng=np.random.default_rng(42)
        m=rng.multinomial(n,np.full(n,1/n),10000)
        ci=np.quantile((m@vals[keep])/(m@mass[keep]),[.025,.975])
        return [float(vals.sum()/mass.sum()),*ci.tolist()]
    x=d['obs'][mask]
    metrics={}
    for k,v in zip(['B','fp','low','stability','peak','low_vs_fp','low_vs_peak'],
                   [*x.T,x[:,2]-x[:,1],x[:,2]-x[:,4]]):
        metrics[k]=dict(class_ci=byclass(v),word_ci=word_ci(byword(v)))
        assert abs(metrics[k]['class_ci'][0]-metrics[k]['word_ci'][0])<1.e-7
    return dict(raw=len(word),paired=int(mask.sum()),words=len(ix),positive_classes=len(np.unique(pos)),
                negative_classes=len(np.unique(neg)),metrics=metrics)


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,_,sha=features(j)
    prev=earlier(j,sha,'weak_coalition')
    q,g,old,_=load_bank(j)
    ck=check_bank(j,m,q,g)
    assert t.equal(h,g[0])
    del q
    sha.update(old)
    T=T.double()
    p=post(B.double(),T)
    packs=[]
    for i in range(0,len(h),48):
        sl=slice(i,i+48)
        pair=witnesses(h[sl],g[1][sl],g[2][sl],B[sl],T)
        packs.append(pair)
        if i%3072==0:print(j,'photo',i,round(time.monotonic()-start,1),flush=True)
    W,S=[t.cat(z) for z in zip(*packs)]
    assert t.isfinite(S).all()
    assert abs(S[:,:,0].exp()-p.gather(1,W)).max()<1.e-8
    del g
    names,L,Y,pi=labels(j)
    _,files,gl,_,_=paths('sketchy_'+j)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert prev['partition']==info
    ids,sha['evaluation_names']=tags(names,T.device)
    c=int(j)-1
    checks=[]
    store={'tight':[],'all':[]}
    for k,ix in enumerate(folds):
        train=folds[1-k]
        v=p[train].T
        gt=gl.cuda()[train]
        order=t.cat([a.argsort(dim=1,descending=True,stable=True).int() for a in v.split(512)])
        u=all_ap(order,gt,len(names),c)
        checks.append(check_words(order,u,gt,c))
        del v,order
        word=W[ix].flatten()
        cls=gl.cuda()[ix,None].expand(-1,32).flatten()
        use=word!=ids[cls]
        right=u[word,cls,0]>=50
        data=S[ix].flatten(0,1)
        d,l,w,y=[z[use].cpu().numpy() for z in (data,cls,word,right)]
        seq=np.lexsort((-d[:,0],w))
        for n,cut in [('tight',.01),('all',np.inf)]:
            store[n].append(group(d[seq],l[seq],w[seq],y[seq],cut,k))
    results={k:report(v) for k,v in store.items()}
    for n,r in results.items():
        print(j,n,r['paired'],r['words'],r['metrics']['low_vs_fp'],flush=True)
    save('photo_stability',j,dict(diagnostic_only=results,inputs=sha,partition=info,word_kd=checks,check=ck,
        seed=42,workers=10,bootstrap_by_class=10000,bootstrap_by_term=10000,device=t.cuda.get_device_name(),
        seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':main(run)
