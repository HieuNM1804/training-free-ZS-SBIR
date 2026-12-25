import numpy as np
# Compare the fast class-sum calculation to direct averaging, with repeated sources.
rng=np.random.default_rng(42);x=rng.normal(size=(100,4,50));c=np.repeat(np.arange(25),4);src=np.arange(100)//2
g=np.repeat(np.arange(25),2);mean=x.reshape(25,4,4,50).mean(1)
for i in range(100):
 a=c[i];p=np.where(g==a)[0];m=rng.choice(np.where(g!=a)[0],size=2,replace=False);b=g[m];u=mean.sum(0)-mean[a]
 F=(u[:,p]-u[:,m]-(mean[b,:,p]-mean[b,:,m]).T)/23
 E=(4*(mean[a][:,p]-mean[a][:,m])-sum(v[:,p]-v[:,m] for v in x[src==src[i]]))/2
 for k in (0,1):
  z=x[:,:,p[k]]-x[:,:,m[k]]
  np.testing.assert_allclose(E[:,k],z[(c==a)&(src!=src[i])].mean(0),atol=1.e-12)
  np.testing.assert_allclose(F[:,k],z[(c!=a)&(c!=b[k])].mean(0),atol=1.e-12)
print('200 comparisons OK')
