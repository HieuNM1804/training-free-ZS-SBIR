from itertools import permutations
import numpy as np
rng=np.random.default_rng(42)
count=0;cases=0;strict=0;exact=0
for n in range(3,8):
 orders=np.array(list(permutations(range(n))));rank=orders.argsort(1);before=rank[:,:,None]<rank[:,None,:]
 for step in range(50):
  base=before[rng.integers(len(orders),size=4 if step else 1)]
  feasible=orders[(~base.all(0)|before).all((1,2))];p=rng.integers(1,n)
  c,f=[np.sort(b[p:,:p].sum(0))for b in (base.all(0),base.any(0))]
  I=np.arange(1,p+1);avg=np.cumsum(I/(I+c))/I;rel=feasible<p;ap=np.cumsum(rel,1)*rel/np.arange(1,n+1)
  for cut in range(1,n+1):
   lo=(I+f<=cut).sum();hi=(I+c<=cut).sum();ub=avg[max(0,lo-1):hi].max(initial=0)
   hits=rel[:,:cut].sum(1);vals=ap[:,:cut].sum(1)/np.maximum(1,hits)
   assert lo<=hits.min() and hi>=hits.max() and vals.max()<=ub+1e-10
   if not step:assert abs(vals.max()-ub)<1e-10
   count+=len(feasible);cases+=1;strict+=int(vals.max()<ub-1e-10);exact+=int(abs(vals.max()-ub)<1e-10)
print('examples, extensions by cutoff, slack, tight',cases,count,strict,exact)
