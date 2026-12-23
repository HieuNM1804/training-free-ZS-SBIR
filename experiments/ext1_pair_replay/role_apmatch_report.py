from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
a=np.load(d/'role_apmatch.npz');x=a['rows'];n=a['n']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for k,f in [('code','role_apmatch'),('pref','role_preference'),('rm','refine_measure')]:
    assert sha(p.with_name(f+'.py'))==a[k]
assert a['ref']==sha(d/'native_support.npz') and a['ck']==np.load(d/'native_support.npz')['ck']
assert a['ev']==np.load(d/'radial.npz')['evaluator']
assert x.shape==(3,2,25,2,4) and a['errs'].max()<.001 and a['mins'][1]>0
assert np.isfinite(x).all() and (x>=0).all() and (x<=x[:,:,:,:,:1]+1e-8).all()
np.testing.assert_allclose(x[1,:,:,:,0],x[2,:,:,:,0],atol=1e-8)
np.testing.assert_allclose(1-x[:,0,:,0,0].sum(1)/n.sum(),a['ap'][[0,1,1]],atol=1e-6)
np.testing.assert_allclose(a['ap'],np.load(d/'role_preference.npz')['ap'][[2,6],0],atol=1.e-6)
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print(a['gpu'],sha(d/'role_apmatch.npz'),a['ap'],a['mins'],a['errs'])
for name,z in zip(['R','z','logz'],x):
 for side,mat in [('all',z[: ,:,0]),('first200',z[:,:,1]),('rest',z[:,:,0]-z[:,:,1])]:
    T=100*(w@mat.mean(0))/(w@n)[:,None]
    U=100*T[:,1:]/T[:,:1]
    v=np.column_stack((T,U,T[:,1]-T[:,2],U[:,0]-U[:,1]))
    print(name,side,'loss neg outside pos pp gaps',' '.join('%.4f [%.4f,%.4f]'%tuple(h) for h in np.vstack([v[0],np.quantile(v[1:],[.025,.975],axis=0)]).T))
    print('seed sums',np.round(mat.sum(1)*100/n.sum(),5))
