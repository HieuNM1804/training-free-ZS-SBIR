"""Paired difference between changing order alone and changing the whole MLP."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def get(key):
    f=np.load(d/(key+'.npz'))
    assert f['code']==sha256(p.with_name(key+'.py').read_bytes()).hexdigest()
    return f
b=get('role_bridge');o=get('role_orderdomains');assert b['ck']==o['ck']
a=b['a'][0,0];h=a[:,:,0,:,:2];n=o['n'];v=o['sums'][:,:,:2].reshape(2,2,25,2)
np.testing.assert_array_equal(a[1,1,1,:,0],n);np.testing.assert_allclose(h[1,1],v[1,1],rtol=0,atol=1e-5)
w=np.random.default_rng(42).multinomial(25,[.04]*25,5000)
print('unmodified z high vs low order | full two-domain intervention | residual restoring magnitudes, includes interaction')
def show(tag,x):
    for depth,t in zip(['AP','P100'],x.T):
        ci=np.quantile(100*(w@t)/(w@n),[.025,.975]);print(tag,depth,'%.5f [%.5f,%.5f] %d'%(100*t.sum()/n.sum(),*ci,(t>0).sum()))
for name,x in [('order',v),('full',h),('rest',h-v)]:
    A,B=x[0];C,D=x[1]
    sketch=(C-A+D-B)/2;photo=(B-A+D-C)/2
    np.testing.assert_allclose(sketch-photo,C-B,atol=1e-10)
    for k,t in [('sketch',sketch),('photo',photo),('gap',C-B)]:show(name+' '+k,t)
