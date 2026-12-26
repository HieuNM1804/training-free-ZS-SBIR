"""Numerical identity check with synthetic arrays only, no data or CLIP required."""
import numpy as np
rng=np.random.default_rng(42)
def norm(x):
    x=np.exp(x-x.max(-1,keepdims=True))
    return x/x.sum(-1,keepdims=True)
a,v,b,c=rng.normal(size=(4,1000,64))*3
z=np.sqrt(norm(a))
def ratio(x):
    return np.log((x*np.sqrt(norm(b))).sum(1)/(x*np.sqrt(norm(c))).sum(1))
y=ratio(np.sqrt(norm(a+v)))
def correction(t):
    return np.log((norm((a+t)/2)*np.exp(v/2)).sum(1))
yhat=ratio(z)+correction(b)-correction(c)
np.testing.assert_allclose(y,yhat,rtol=0,atol=1e-12)
assert np.array_equal(y>0,yhat>0)
print('synthetic',len(y),np.abs(y-yhat).max())
