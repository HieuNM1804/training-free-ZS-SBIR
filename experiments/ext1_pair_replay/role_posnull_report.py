from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve(); d=p.parents[2]/'docs/results/ext1-pair-replay'
a=np.load(d/'role_posnull.npz');r=np.load(d/'radial.npz');z=np.load(d/'role_visualdepth.npz')
def digest(f):return sha256(f.read_bytes()).hexdigest()
assert a['code']==digest(p.with_name('role_posnull.py')) and a['sec']==digest(p.with_name('role_secant.py'))
assert a['sk']==r['sketch'] and a['ph']==r['photo'] and a['ev']==r['evaluator']
assert a['ck']==np.load(d/'role_pairrecover.npz')['ck']
y,s=r['y'],r['src'];n=np.bincount(y)
print(a['gpu'],a['code'],digest(d/'role_posnull.npz'))
print('corr min mean max',a['corr'].min(),a['corr'].mean(),a['corr'].max(),'sketch and photo projection',a['q'],a['g'])
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
x=np.concatenate([a['a'][:,0],a['extra']],2)
np.testing.assert_allclose(a['a'][:,1],np.broadcast_to(np.stack((n,n,n*0+100),1),(2,25,3)),rtol=0,atol=1e-8)
np.testing.assert_allclose(x[0][:,[0,1,3,4]],z['sums'][2],rtol=0,atol=.001)
np.testing.assert_allclose(x[0,:,2],np.bincount(y,r['a'][3,:,2]/np.bincount(s)[s]),rtol=0,atol=.001)
for i,name in enumerate(['AP','P100','source','AP200','P200']):
    t=x[:,:,i];m=100*(w@t.T)/(w@(n*0+100 if i==2 else n))[:,None];v=m[:,1]-m[:,0]
    print(name,'%.5f %.5f delta %.5f [%.5f,%.5f]'%(*m[0],v[0],*np.quantile(v[1:],[.025,.975])),(t[1]>t[0]).sum())
