"""Coordinate changes and the predeclared channel test. No parameter selection."""
from .role_leader_report import d,p,sha,np,r

def rank(x):
    s,c=np.unique(x,return_counts=True);a=(c.cumsum()-.5*c)[np.searchsorted(s,x)];z=a-a.mean();return z/np.linalg.norm(z)

def report():
    prev=None
    for dev,k in enumerate('bn'):
        f=d/f'role_{k}gauge.npz';a=np.load(f);ref=np.load(d/f'role_{k}gentropy.npz')
        assert a['code']==sha(p.with_name('role_bgauge.py')) and a['ref']==sha(d/'native_support.npz')
        assert a['ev']==r['ev'] and a['ck']==r['ck'] and str(a['dev'])==str(dev)
        assert a['err']<2e-6 and all(a['file'+j]==ref['file'+j] for j in 'qg')
        g=a['gamma'];z=a['tests'];assert g.shape==(768,) and g.min()>0 and a['n']==[601,32875][dev]
        assert z[:,[0,2,3]].max()<1e-11 and z[0,1]<1e-11 and z[1,1]>1e-3
        assert prev is None or np.array_equal(g,prev);prev=g
        h=2*a['uv']/(a['u']+a['v']);assert np.isfinite(h).all() and (abs(h)<=1).all()
        x,y=rank(1/g),rank(h);rho=x@y;rng=np.random.default_rng(42)
        null=np.array([rng.permutation(x)@y for _ in range(5000)])
        print(k,a['gpu'],sha(f),'names',a['n']);print('errors',z)
        print('r range',h.min(),h.max(),'rho',round(rho,7),'p',round((1+(null>=rho).sum())/5001,7))
if __name__=='__main__':report()
