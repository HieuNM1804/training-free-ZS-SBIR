"""Control both global readouts and split patch robustness into word and image terms."""
from photo_stability import *


def comparison(scores):
    D=scores[:,:,3]
    values,idx=D.sort(1)
    med=t.where(D<=values[:,15:16],values[:,16:17],values[:,15:16])
    check=D[:8,None,:].expand(-1,32,-1).masked_select(~t.eye(32,dtype=t.bool,device=D.device)).view(-1,32,31)
    assert t.equal(check.median(2).values,med[:8])
    return t.cat([scores,med.unsqueeze(-1),(D-med).unsqueeze(-1)],2)


def pairs(z,l,w,y,k):
    # Sorted by word then FP. List all pairs inside each FP interval.
    r={}
    for key,cut in [('tight',.01),('wide',.05)]:
        aa,bb=[],[]
        for j in range(1,len(l)):
            valid=(w[j:]==w[:-j])&(z[:-j,1]-z[j:,1]<=cut)
            if not valid.any():break
            use=valid&(y[j:]!=y[:-j])&(abs(z[:-j,0]-z[j:,0])<=cut)
            a=np.flatnonzero(use)
            if len(a):
                aa.append(a)
                bb.append(a+j)
        a,b=np.concatenate(aa),np.concatenate(bb)
        y0=y[a].astype(int)
        obs=50+50*np.sign(z[a]-z[b])*(2*y0[:,None]-1)
        lab=np.where(y0,l[a],l[b])
        opp=np.where(y0,l[b],l[a])
        assert (lab!=opp).all()
        r[key]=dict(half=k,obs=obs,lab=lab,opp=opp,tokens=w[a],direction=y0)
    return r


def within(u,words,cls,ids,z):
    ok=words!=ids[cls[:,None]]
    status=u[words,cls[:,None],0]>=50
    pos=t.where(ok[:,:-1]&ok[:,1:]&(status[:,:-1]!=status[:,1:]))
    good=status[:,:-1][pos]
    d=(z[:,:-1]-z[:,1:])[pos]
    win=50+50*d.sign()*(good.long()*2-1)[:,None]
    return win.cpu().numpy(),cls[pos[0]].cpu().numpy(),good.long().cpu().numpy()


def paired(rows):
    # Reuse the same paired estimators with the last columns set to D / median / residual.
    values=[]
    for r in rows:
        s=r['obs']
        values.append(dict(r,obs=s[:,[0,1,3,5,6]]))
    meta=report(values)
    result=meta['metrics']
    meta['metrics']={k:v for k,v in zip(['B','fp','D','median','residual','D_vs_fp','D_vs_residual'],result.values())}
    adjusted=[dict(r,obs=r['obs'][:,[0,5,3,1,6]]) for r in rows]
    meta['metrics']['D_vs_median']=report(adjusted)['metrics']['low_vs_fp']
    return meta


def within_report(rows):
    data,y,good=[np.concatenate(v) for v in zip(*rows)]
    n=int(y.max())+1
    counts=np.bincount(y*2+good,minlength=n*2).reshape(-1,2)
    valid=(counts>0).all(1)
    def avg(x):
        total=np.bincount(y*2+good,weights=x,minlength=n*2).reshape(-1,2)
        a=(total[valid]/counts[valid]).mean(1)
        return interval(a,np.arange(len(a)))
    return dict(n=len(y),classes=int(valid.sum()),metrics={k:avg(v) for k,v in
        zip(['B','fp','low','D','peak','median','residual'],data.T)})

def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,_,sha=features(j)
    prev=earlier(j,sha,'photo_stability')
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
    S=comparison(S)
    del g
    names,L,Y,pi=labels(j)
    _,files,gl,_,_=paths('sketchy_'+j)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert prev['partition']==info
    ids,sha['evaluation_names']=tags(names,T.device)
    c=int(j)-1
    checks=[]
    store={'tight':[],'wide':[]}
    adj=[]
    for k,ix in enumerate(folds):
        train=folds[1-k]
        v=p[train].T
        gt=gl.cuda()[train]
        order=t.cat([a.argsort(dim=1,descending=True,stable=True).int() for a in v.split(512)])
        u=all_ap(order,gt,len(names),c)
        checks.append(check_words(order,u,gt,c))
        del v,order
        adj.append(within(u,W[ix],gl.cuda()[ix],ids,S[ix]))
        word=W[ix].flatten()
        cls=gl.cuda()[ix,None].expand(-1,32).flatten()
        use=word!=ids[cls]
        right=u[word,cls,0]>=50
        data=S[ix].flatten(0,1)
        d,l,w,y=[z[use].cpu().numpy() for z in (data,cls,word,right)]
        seq=np.lexsort((-d[:,1],w))
        for n,r in pairs(d[seq],l[seq],w[seq],y[seq],k).items():store[n].append(r)
    results={k:paired(v) for k,v in store.items()}
    for n,r in results.items():
        print(j,n,r['paired'],r['words'],{k:round(v['class_ci'][0],2) for k,v in r['metrics'].items()},flush=True)
    results['within']=within_report(adj)
    print(j,'within',results['within']['metrics']['D'],flush=True)
    save('photo_control',j,dict(diagnostic_only=results,inputs=sha,partition=info,word_kd=checks,check=ck,
        seed=42,workers=10,bootstrap_by_class=10000,bootstrap_by_term=10000,device=t.cuda.get_device_name(),
        seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':main(run)
