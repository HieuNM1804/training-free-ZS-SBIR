"""Bound contributions of positives whose leading names are disjoint."""
from .role_codetransfer_report import codes,d,np,r
from itertools import product

def bounds(a,m):
    return np.maximum(0.,a-m),np.maximum(0.,1.-a-m),np.minimum(1.-a,1.-m)

def report():
    for z in product(range(3),repeat=8):
        t=np.array(z);h=t>0;n=h.sum()
        if not n:continue
        p=h.cumsum()/np.arange(1,len(t)+1)
        b,c,u=bounds(p[h].mean(),(t==1).mean()/h.mean())
        assert p[t==2].sum()/n>=b-1e-12 and c-1e-12<=((1-p)[t==2]).sum()/n<=u+1e-12
    W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[.04]*25,5000)])
    y=r['g'][r['s']];g=r['g'];den=W@np.bincount(y)
    def avg(a):return (W@np.bincount(y,weights=a))/den
    def ci(a):return np.round(100*np.r_[a[0],np.quantile(a[1:],[.025,.975])],4)
    for k in 'BWN':
        if k=='W':Q=r['Wqt'][:,None];G=r['Wgt'][:,None]
        else:
            h=k.lower();codes(h,2)
            Q=np.load(d/f'role_{h}signmap.npz')['idx'];G=np.load(d/f'role_{h}leader.npz')[k+'id']
        a=r[k][:,0].astype(float);A=avg(a)
        assert len(Q)==14179 and len(G)==17100 and ((a>=0)&(a<=1)).all()
        for w in range(1,Q.shape[1]+1):
            m=np.zeros(len(y))
            for j in range(25):
                q=Q[y==j,:w];v=G[g==j,:w]
                m[y==j]=(q[:,None,:,None]==v[None,:,None,:]).any((2,3)).mean(1)
            b,c,u=map(avg,bounds(a,m))
            print(k,w,'AP,match',np.round(100*np.array([A[0],avg(m)[0]]),5))
            print('min AP',ci(b),'fraction',ci(b/A))
            print('loss fraction min',ci(c/(1-A)),'max',ci(u/(1-A)))
            null=avg((1-a)*(1-m));assert np.all((null>=0)&(null<=1-A+1e-12))
            print('null share',ci(null/(1-A)),'min excess',ci((c-null)/(1-A)))
            print('zero queries',ci(avg((m==0).astype(float))),'zero loss share',ci(avg((m==0)*(1-a))/(1-A)))

if __name__=='__main__':report()
