"""Offline verification of the full, first-two, complement and shuffled queries."""
from .role_codetransfer_report import codes,np,d,r,p,sha


def report():
    W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[.04]*25,5000)])
    g=r['g'];y=g[r['s']];assert len(y)==14179 and len(g)==17100
    for k in 'bn':
        codes(k,2);code=k.upper();name='role_'+k+'posttwo';a=np.load(d/(name+'.npz'))
        assert a['dev']==str(int(k=='n')) and a['ev']==r['ev'] and a['ck']==r['ck']
        for key,f in [('code','role_bposttwo'),('caller',name),('pv','paired_rivals'),('src','role_b1inverse')]:
            assert a[key]==sha(p.with_name(f+'.py'))
        assert a['ref']==sha(d/'native_support.npz') and a['check'].max()<2e-5
        Q=a['idx'];G=np.load(d/f'role_{k}leader.npz')[code+'id']
        assert np.array_equal(Q,np.load(d/f'role_{k}signmap.npz')['idx'])
        miss=np.zeros(len(y),bool)
        for i in range(25):miss[y==i]=~np.isin(Q[y==i],G[g==i]).any(1)
        data=a['data'].astype(float);assert data.shape==(14179,4,2) and np.isfinite(data).all()
        err=abs(data[:,0]-r[code][:,:2]);assert err.mean(0).max()<1e-6
        print(k,a['gpu'],a['check'],err.max(0),err.mean(0))
        F,H,R,P=data[:,:,0].T
        for tag,b in [('all',np.ones(len(y),bool)),('none',miss),('some',~miss)]:
            den=W@np.bincount(y,weights=b)
            def ci(v):
                z=100*(W@np.bincount(y,weights=b*v))/den
                return np.round(np.r_[z[0],np.quantile(z[1:],[.025,.975])],5)
            print(tag,b.sum(),np.round(100*data[b].mean(0),5))
            for nm,v in [('F-H',F-H),('F-R',F-R),('F-P',F-P)]:
                print(nm,ci(v),'increase decrease',np.round(100*np.array([v[b].clip(min=0).mean(),v[b].clip(max=0).mean()]),5))
            print('F wins',ci((F>H)&(F>R)),'oracle gain',ci(np.maximum.reduce([F,H,R])-F))

if __name__=='__main__':report()
