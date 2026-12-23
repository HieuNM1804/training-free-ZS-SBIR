"""Invariant attention and a finite example with identical marginals."""
import numpy as np
from pathlib import Path
from hashlib import sha256

p=Path(__file__).resolve()
d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):
    return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_addressproof.npz')
assert f['code']==sha(p.with_name('role_addressproof.py'))
assert f['ref']==sha(d/'native_support.npz') and f['ck']==np.load(d/'native_support.npz')['ck']
assert f['fixed']==sha(p.parents[2]/'tf_sbir/static_patch_read.py')
np.testing.assert_array_equal(f['n'],[14179,17100])
err=f['errors']
assert err.shape==(2,9) and np.isfinite(err).all() and err[:,0].max()<1e-6 and err[:,1:7].max()<1e-9
assert f['stats'].shape==(2,2) and (f['stats']>0).all() and (f['stats']<1).all()
print(f['gpu'],sha(d/'role_addressproof.npz'))
print('rows sketch photo. cols fixed32-replay, native (head,post,final), fixed (head,post,final), fp64-fp32 (native,fixed)')
print(err)
print('same nominal top location native vs fixed before sorting')
print(f['stats'])
# Two independent keys and an identical uniform address law for both heads.
# Changing only the second address labelling preserves the mean and single-head second moments.
a=np.array([[1.,0.],[-1.,0.]])
b=np.array([[0.,1.],[0.,-1.]])
def gram(x):return x.T@x/len(x)
np.testing.assert_array_equal((a+b).mean(0),(a+b[::-1]).mean(0))
np.testing.assert_array_equal(gram(b),gram(b[::-1]))
np.testing.assert_array_equal(gram(a+b),np.array([[1.,1.],[1.,1.]]))
np.testing.assert_array_equal(gram(a+b[::-1]),np.array([[1.,-1.],[-1.,1.]]))
print('same means and single-head moments, distinct cross terms OK')
