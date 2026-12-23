"""Ext-1 only. Keep gallery fixed and swap first two sketch probabilities."""
from .role_codetransfer_report import codes,d,np,r


def report():
    W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[.04]*25,5000)])
    g=r['g'];s=r['s'];y=g[s]
    def ci(t,n):
        b=W@n;ok=b>0
        z=100*(W@t)[ok]/b[ok]
        return np.round(np.r_[z[0],np.quantile(z[1:],[.025,.975])],5)
    for k in 'bn':
        codes(k,2);a=np.load(d/f'role_{k}signmap.npz');Q=a['idx'];G=np.load(d/f'role_{k}leader.npz')[k.upper()+'id']
        valid=np.zeros_like(Q,dtype=bool)
        for j in range(25):valid[y==j]=np.isin(Q[y==j],G[g==j])
        base,swap=a['met'][:,:,0].astype(float);v=swap-base;gap=a['gap'].astype(float)
        hit=~valid[:,0]&valid[:,1];miss=~valid.any(1)
        for tag,m in [('all',np.ones_like(hit)),('hit',hit),('miss',miss)]:
            n=np.bincount(y,weights=m)
            print(k,tag,m.sum(),'base swap gap',np.round([100*base[m].mean(),100*swap[m].mean(),gap[m].mean()],5))
            print('swap',ci(np.bincount(y,weights=v*m),n),'ceiling gain',ci(np.bincount(y,weights=v.clip(min=0)*m),n))
        for label,u in [('class',y),('source',s)]:
            keys,idx=np.unique(np.stack([y,u,Q[:,0]],axis=1),axis=0,return_inverse=True);idx=idx.ravel();cls=keys[:,0]
            def pool(b):return np.bincount(idx,weights=b)
            n1,n0=pool(hit),pool(miss);w=np.minimum(n1,n0);n=np.bincount(cls,weights=w)
            print(label,'pairs classes',int(n.sum()),sum(n>0))
            if n.sum()==0:continue
            for nm,x in [('swap',v),('base',base),('logit gap / 100',gap/100)]:
                e=pool(hit*x)/np.maximum(1,n1)-pool(miss*x)/np.maximum(1,n0)
                print(nm,ci(np.bincount(cls,weights=w*e),n))

if __name__=='__main__':report()
