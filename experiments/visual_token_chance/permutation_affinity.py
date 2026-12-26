import itertools, numpy as np
rng=np.random.default_rng(42)
def decompose(x):
 x=np.sqrt(x/x.sum());a=x.sum()/np.sqrt(len(x));z=x-x.mean();return x,a,z/np.linalg.norm(z)
for n in range(2,9):
 x,a,u=decompose(rng.exponential(size=n));y,b,v=decompose(rng.exponential(size=n))
 dots=np.asarray(list(itertools.permutations(y)))@x
 np.testing.assert_allclose(dots.mean(),a*b,atol=1e-14)
 np.testing.assert_allclose(dots.var(),(1-a*a)*(1-b*b)/(n-1),atol=1e-14)
 np.testing.assert_allclose((x@y-dots.mean())/dots.std(),np.sqrt(n-1)*(u@v),atol=1e-12)
 print(n,len(dots),dots.mean(),dots.std())
print('Exact permutation moments and standardized scores PASS')
