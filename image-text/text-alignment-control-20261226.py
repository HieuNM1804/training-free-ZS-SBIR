"""Synthetic test of an image-text alignment control. No benchmark inputs."""
import numpy as np
rng=np.random.default_rng(42)
unit=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
def transplant(order,values):
    out=np.empty_like(order)
    np.put_along_axis(out,order.argsort(kind='stable'),np.sort(values),axis=-1)
    return out
A,B=unit(rng.normal(size=(2,320,64)))
x,y=unit(rng.normal(size=(2,7,64)))
perm=rng.permutation(64)
R=lambda b:b[:,perm]
np.testing.assert_allclose(A@B.T,R(A)@R(B).T,atol=1e-12)
np.testing.assert_allclose(A@A.T,R(A)@R(A).T,atol=1e-12)
np.testing.assert_allclose(B@B.T,R(B)@R(B).T,atol=1e-12)
for v,t in ((x,A),(y,B)):
    real,sham=v@t.T,v@R(t).T
    hybrid=transplant(sham,real)
    np.testing.assert_array_equal(np.sort(hybrid),np.sort(real))
    np.testing.assert_array_equal(hybrid.argsort(),sham.argsort())
    np.testing.assert_array_equal(transplant(real,real),real)
    np.testing.assert_allclose(np.sort(unit(np.exp(50*hybrid))),np.sort(unit(np.exp(50*real))),atol=1e-12)
    assert np.max(abs(hybrid-real))>0.01
p=rng.permutation(len(A));f=lambda a,b:unit(np.exp(50*x@a.T))@unit(np.exp(50*y@b.T)).T
np.testing.assert_allclose(f(A,B),f(A[p],B[p]),atol=1e-12)
print('PASS synthetic: paired bank Gram, order, spectrum, trivial relabeling')
