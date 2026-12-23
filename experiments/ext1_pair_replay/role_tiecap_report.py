"""Expected AP upper bound when all zero-overlap scores tie."""
from .role_disjoint_report import codes,d,np,r
from itertools import combinations

def cap(pos,neg,total,n):
    h=np.r_[0.,np.cumsum(1./np.arange(1,n+1))]
    m=n-pos-neg;inside=total-pos
    assert np.all((0<=inside)&(inside<=m))
    b=h[pos+m]-h[pos]
    return (pos+inside/np.maximum(m,1)*((pos+1)*b+(inside-1)/np.maximum(m-1,1)*(m-(pos+1)*b)))/total

def check():
    for n in range(1,10):
        for p in range(n+1):
            for t in range(p,n+1):
                for r0 in range(max(p,1),t+1):
                    ps=[]
                    for ind in combinations(range(p,t),r0-p):
                        z=np.zeros(n);z[:p]=1;z[list(ind)]=1
                        ps.append((z*z.cumsum()/np.arange(1,n+1)).sum()/r0)
                    assert abs(np.mean(ps)-cap(p,n-t,r0,n))<1e-12

def report():
    check();print('expected AP check OK')
    W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[.04]*25,5000)])
    g=r['g'];y=g[r['s']];n=len(g);den=W@np.bincount(y)
    def ci(v):
        b=100*(W@np.bincount(y,weights=v))/den
        return np.round([b[0],*np.quantile(b[1:],[.025,.975])],5)
    for k in 'BWN':
        if k=='W':Q=r['Wqt'][:,None];G=r['Wgt'][:,None]
        else:
            h=k.lower();codes(h,2)
            Q=np.load(d/f'role_{h}signmap.npz')['idx'];G=np.load(d/f'role_{h}leader.npz')[k+'id']
        a=r[k][:,0].astype(float);total=np.bincount(g)[y];assert len(Q)==14179 and len(G)==17100
        for w in range(1,Q.shape[1]+1):
            # Count each photo once even when two leading names match.
            def freq(v,u):
                if w==1:return np.bincount(v[:,0],minlength=32875)[u[:,0]]
                one=np.bincount(v.ravel(),minlength=32875)[u].sum(1)
                def key(z):
                    i,j=np.sort(z.astype(np.int64),axis=1).T
                    assert (i<j).all()
                    return i*32875+j
                z=np.sort(key(v));b=key(u)
                return one-(np.searchsorted(z,b,'right')-np.searchsorted(z,b,'left'))
            count=freq(G,Q);pos=np.zeros_like(count)
            for j in range(25):pos[y==j]=freq(G[g==j],Q[y==j])
            neg=count-pos;upper=cap(pos,neg,total,n)
            assert (neg>=0).all() and (upper>=0).all() and (upper<=1+1e-12).all()
            print(k,w,'AP',ci(a),'cap',ci(upper))
            print('gap',ci(a-upper),'no-match gap contribution',ci((a-upper)*(pos==0)))

if __name__=='__main__':report()
