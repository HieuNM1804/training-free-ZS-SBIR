from pathlib import Path
import numpy as np, hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
a=np.load(d/'role_pairrecover.npz');x=a['x']
for k,f in [('code','role_pairrecover'),('pref','role_preference'),('rm','refine_measure')]:
    assert hashlib.sha256(p.with_name(f+'.py').read_bytes()).hexdigest()==a[k]
assert (x>=0).all() and np.isfinite(x).all()
np.testing.assert_allclose(x[:,:,0,0],5000-50*np.eye(25),atol=1e-7)
np.testing.assert_allclose(x[:,:,1,9:],x[:,:,1,:1]*.5+np.zeros((25,25,2)),atol=1e-8)
assert (x[:,:,5,0]<=x[:,:,3,0]+1e-9).all()
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print(a['gpu'],a['ck'],hashlib.sha256((d/'role_pairrecover.npz').read_bytes()).hexdigest())
print('mass, paired accuracy for',*a['tags'],', then individual accuracy')
for tag,h in [('within',np.eye(25)[None]*w[:,:,None]),('between',w[:,:,None]*w[:,None,:]*(1-np.eye(25)))]:
    z=(h.reshape(len(w),625)@x.reshape(625,-1)).reshape(len(w),6,11)
    assert (z[:,:,0]>0).all()
    v=z/z[:,:,:1];v[:,:,0]=z[:,:,0]/z[:,0,:1]
    if tag=='within':
        assert abs(v[0,0,5]-.61919)<1e-5
    for k,g in enumerate(['all','z','R','zR','clsR','zRcls']):
        t=100*v[:,k];print(tag,g,' '.join('%.3f [%.3f,%.3f]'%tuple(i) for i in np.vstack([t[0],np.quantile(t[1:],[.025,.975],axis=0)]).T))
