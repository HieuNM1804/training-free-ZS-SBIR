from null89 import baseline
import itertools as it,numpy as np
rng=np.random.default_rng(42)
y=np.array([0,0,0,1,1,1,2,2,2,2]);m=y==0
for j in range(30):
    x=rng.integers(0,6,(2,len(y))).astype('f');r=np.zeros(len(y),int);r[:3]=[3,201,1055]
    est=baseline(x,r,y,0);allh=[]
    for a,b in it.product(it.permutations([3,4,5]),it.permutations([6,7,8,9])):
        h=((x[0,list(a+b)]>x[0,m,None])&(x[1,~m]>x[1,m,None])).sum(1);allh.append(h)
    h=np.array(allh);ex=np.stack([h.mean(0),h.min(0),h.max(0)],1)/r[m,None]/3
    np.testing.assert_allclose(est[:,:3],ex,atol=1e-13)
print('30 x 144 permutations exact including ties')
