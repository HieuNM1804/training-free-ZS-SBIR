"""Compare label-assisted proxies on the same gallery. Never save a map."""
from .role_permap_report import np,r,d,y,sha,p,linear_sum_assignment


def ap_binary(a,n,N):
    # a[c,j] positives in group j; n[c] positives altogether.
    H=np.r_[0.,np.cumsum(1./np.arange(1,N+1))]
    b=a.sum(0,keepdims=True)
    def block(m,t,prior,k):
        h=H[k+m]-H[k]
        f=t/np.maximum(m,1)
        return f*((prior+1)*h+(t-1)/np.maximum(m-1,1)*(m-(k+1)*h))
    return (block(b,a,0,0)+block(N-b,n-a,a,b))/n


def check():
    from itertools import combinations
    for N in range(2,10):
        for k in range(1,N):
            h=np.zeros((len(list(combinations(range(N),k))),N))
            for i,ix in enumerate(combinations(range(N),k)):h[i,list(ix)]=1
            ap=(h*h.cumsum(1)/np.arange(1,N+1)).sum(1)/k
            for m in range(N+1):
                t=h[:,:m].sum(1).astype(int);a=np.unique(t)
                z=ap_binary(np.array([a,m-a]),np.array([[k],[N-k]]),N)
                assert np.allclose(z[0],[ap[t==v].mean() for v in a],atol=1e-12,rtol=0)


def report():
    check();print('binary AP enumeration OK')
    atom=np.load(d/'role_b1atoms.npz');g=r['g'];s=r['s'];ids=np.unique(s)
    assert atom['ref']==sha(d/'native_support.npz') and atom['code']==sha(p.with_name('role_b1atoms.py'))
    sk=np.load(d/'role_bsignmap.npz');ph=np.load(d/'role_bleader.npz')
    for item,path in [(sk,'role_bsignmap.py'),(ph,'role_bleader.py')]:
        assert item['ref']==atom['ref'] and item['code']==sha(p.with_name(path))
    q=sk['idx'][:,0].astype(int);v=ph['Bid'][:,0].astype(int);x=atom['atoms'][0,:,:,0].astype(float)
    assert len(g)==len(v)==17100 and len(q)==14179
    a=np.bincount(g*601+v,minlength=601*25).reshape(25,-1);n=a.sum(1,keepdims=True)
    f=a/n;M=(25*f-f.sum(0))/24;T=ap_binary(a,n,len(g))
    W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[.04]*25,5000)])
    def ci(t):
        b=100*(W@np.bincount(y,weights=t))/(W@np.bincount(y))
        return np.round([b[0],*np.quantile(b[1:],[.025,.975])],5)
    rows=[]
    for seed in range(42,92):
        rng=np.random.default_rng(seed)
        h=np.concatenate([rng.permutation(ids[g[ids]==j])[:50] for j in range(25)])
        half=np.isin(s,h);score=np.full((3,len(y)),np.nan);supp=np.zeros(len(y),bool)
        for use in [half,~half]:
            c=np.bincount((q*25+y)[use],minlength=601*25).reshape(601,25)
            supp[~use]=c.sum(1)[q[~use]]>0
            for j,A in enumerate([M,T,x]):
                perm=linear_sum_assignment(c@A,maximize=True)[1]
                score[j,~use]=x[y[~use],perm[q[~use]]]
        assert np.isfinite(score).all();m,t,a=score
        if seed==42:
            print('original',ci(x[y,q]),'support',supp.sum())
            for k,v in zip(('contrast','binary','actual','actual-binary','actual-contrast','binary-contrast','supported gap contribution'),[m,t,a,a-t,a-m,t-m,(a-t)*supp]):print(k,ci(v))
        rows.append([m.mean(),t.mean(),a.mean(),(a-t).mean(),(a-m).mean(),(t-m).mean()])
    print('50 splits min med max',np.round(100*np.quantile(rows,[0,.5,1],axis=0),5))
    print('positive splits',np.sum(np.asarray(rows)[:,3:]>0,axis=0))

if __name__=='__main__':report()
