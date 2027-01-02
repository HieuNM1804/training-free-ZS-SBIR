"""Minimum-norm point of a small convex hull, one independent sketch at a time."""
from pair_language import *

KEYS=('cap','original','reverse','shuffled','mean','g')


def wolfe(v):
    # Nearest point of conv(v) to the origin. Positive norm makes its direction
    # the spherical maximin center by the projection inequality.
    m=(v@v.mT).cpu().numpy()
    n,k,_=m.shape
    a=np.zeros((n,k))
    a[:,0]=1
    active=a.astype(bool)
    idx=np.arange(n)
    for i in range(6*k+1):
        if not len(idx):break
        g=(m[idx]@a[idx,:,None])[:,:,0]
        loss=(a[idx]*g).sum(1)-g.min(1)
        choose=loss>1.e-10
        idx=idx[choose]
        if not len(idx):break
        active[idx,g[choose].argmin(1)]=True
        todo=idx
        for _ in range(k+1):
            if not len(todo):break
            on=active[todo]
            G=m[todo]*(on[:,:,None]&on[:,None,:])
            G[:,np.arange(k),np.arange(k)]+=np.where(on,1.e-12,1.)
            b=np.linalg.solve(G,on.astype(float)[:,:,None])[:,:,0]
            b/=b.sum(1,keepdims=True)
            inside=(b>=0).all(1)
            a[todo[inside]]=b[inside]
            todo=todo[~inside]
            if not len(todo):break
            b=b[~inside]
            prev=a[todo]
            frac=np.divide(prev,prev-b,out=np.full_like(prev,np.inf),where=b<0).min(1,keepdims=True)
            z=prev+frac*(b-prev)
            active[todo]=z>1.e-12
            z[~active[todo]]=0
            a[todo]=z/z.sum(1,keepdims=True)
        assert not len(todo)
    assert np.isfinite(a).all() and abs(a.sum(1)-1).max()<1.e-9 and a.min()>-1.e-12
    w=t.as_tensor(a,device=v.device)
    base=(w[:,None]@v).squeeze(1)
    norm=base.norm(dim=1)
    assert norm.min()>1.e-7
    u=base/norm[:,None]
    # Attained lower bound versus a feasible dual upper bound.
    diff=norm-(v@u[:,:,None]).squeeze(2).amin(1)
    assert diff.max()<1.e-7,diff.max()
    check=[float(diff.max()),float(norm.min()),float((w>1.e-9).sum(1).double().mean()),i]
    return u,check


def read(f,Q,v,T):
    ang=(v*f[:,None]).sum(2)
    ix=ang.argsort(dim=1,descending=True,stable=True)[:,:12]
    unit=lambda x:t.nn.functional.normalize(x.double(),dim=-1)
    e=unit(f)[:,None]
    p=unit(v[t.arange(len(f),device=f.device)[:,None],ix])
    par=(p*e).sum(2,True)*e
    residual=p-par
    g=unit(post(Q.double(),T)@T-T.mean(0))
    sign=t.where((residual*g[:,None]).sum(2,True)<0,-1.,1.).double()
    perm=t.randperm(12,generator=t.Generator().manual_seed(42)).to(T.device)
    signed=par+residual*sign
    allsets=t.cat([signed,p,par-residual*sign,par+residual*sign[:,perm]])
    assert (allsets.norm(dim=2)-1).abs().max()<1.e-8
    result,chk=wolfe(allsets)
    a,b,c,d=result.chunk(4)
    return dict(cap=a,original=b,reverse=c,shuffled=d,mean=unit(signed.mean(1)),g=g),chk


def score(f,Q,v,h,B,T):
    z,_=read(f,Q,v,T)
    return dict(fp=f@h.T,p376=post(Q.double(),T)@post(B.double(),T).T,
                **{k:a@h.double().T for k,a in z.items()})


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    old=earlier(j,sha,'error_triad')
    T=T.double()
    codes=[]
    checks=[]
    for i in range(0,len(f),768):
        sl=slice(i,i+768)
        z,ck=read(f[sl],Q[sl],V[sl,1:].cuda(),T)
        checks.append(ck)
        codes.append(z)
        if i%4608==0:print(j,i,ck,flush=True)
    p=post(B.double(),T)
    s=dict(fp=f@h.T,p376=t.cat([post(v.double(),T)@p.T for v in Q.split(384)]))
    del p
    for k in KEYS:
        s[k]=t.cat([z[k] for z in codes])@h.double().T
    ck=shots(j,m,score,s,T)
    info=dict(max_gap=max(a[0] for a in checks),min_radius_cos=min(a[1] for a in checks),
        max_iterations=max(a[3] for a in checks))
    summarize('signed_cap',j,sha,ck,old,s,'cap',start,solver=info)


if __name__=='__main__':main(run)
