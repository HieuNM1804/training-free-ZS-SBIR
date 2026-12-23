"""Ext-1 conditional replay. These strata use labels only after scoring."""
from .role_codetransfer_report import codes,d,p,sha,np,r

def report():
    W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[.04]*25,5000)])
    g=r['g'];y=g[r['s']];assert len(y)==14179 and len(g)==17100
    def ratio(t,n):
        z=W@n;u=100*(W@t)[z>0]/z[z>0]
        return np.round(np.r_[u[0],np.quantile(u[1:],[.025,.975])],4)
    for k in 'bn':
        h=k.upper();codes(k,2);a=np.load(d/f'role_{k}axis.npz');X=a['data']
        assert a['ref']==sha(d/'native_support.npz') and a['code']==sha(p.with_name('role_'+k+'axis.py'))
        err=abs(X[:,:2]-r[h][:,:2]);print('abs error count max mean',np.count_nonzero(err),err.max(),err[:,0].mean())
        assert a['ev']==r['ev'] and err.max()<6e-6 and err[:,0].mean()<3e-9 and err[:,1].max()==0
        Q=np.load(d/f'role_{k}signmap.npz')['idx'];G=np.load(d/f'role_{k}leader.npz')[h+'id']
        miss=np.zeros(len(y),bool)
        for i in range(25):miss[y==i]=~np.isin(Q[y==i],G[g==i]).any(1)
        F,H,R=r[h][:,0].astype(float),X[:,4],X[:,8];print(k,'zero',miss.sum())
        for tag,b in [('all',np.ones(len(y),bool)),('none',miss),('some',~miss)]:
            n=np.bincount(y,weights=b)
            print(tag,'F H R',np.round(100*np.array([F[b].mean(),H[b].mean(),R[b].mean()]),5))
            for nm,v in [('F-H',F-H),('F-R',F-R)]:
                print(nm,ratio(np.bincount(y,weights=b*v),n),'positive negative',np.round([100*np.maximum(v[b],0).mean(),100*np.minimum(v[b],0).mean()],4))
        # Cell mean contrast, weighted by the smaller count in each cell.
        keys,uid=np.unique(np.stack([y,Q[:,0]],1),axis=0,return_inverse=True);uid=uid.ravel()
        def pool(b):return np.bincount(uid,weights=b)
        n1,n0=pool(miss),pool(~miss);w=np.minimum(n1,n0);cls=keys[:,0]
        n=np.bincount(cls,weights=w);print('pairs',int(n.sum()),'classes',sum(n>0))
        for nm,v in [('F-H',F-H),('F-R',F-R)]:
            v1=pool(v*miss)/np.maximum(n1,1);v0=pool(v*~miss)/np.maximum(n0,1)
            print(nm,'none - some',ratio(np.bincount(cls,weights=w*(v1-v0)),n))

if __name__=='__main__':report()
